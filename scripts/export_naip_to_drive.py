# scripts/export_naip_to_drive.py
"""GEE NAIP 全火场导出器：CAMP 90 格网格灾前/灾后 NAIP -> Google Drive。

坐标保障：每格导出用 dimensions + crsTransform 锁定输出网格（不用 region+scale），
启动时用火场边界重算 bbox 并与 cells.json 断言一致。
日期保障：提交前逐格查询源景 system:time_start，断言 灾前 < 起火日 < 灾后，
provenance 写入 gee_drive_manifest.json（GEE 导出 tif 无自定义 tag）。

用法：
  python scripts/export_naip_to_drive.py --dry-run --cells r04:c04   # 单格干跑
  python scripts/export_naip_to_drive.py                              # 全量提交
  python scripts/export_naip_to_drive.py --monitor                    # 监控
  python scripts/export_naip_to_drive.py --retry-failed               # 重提失败格
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ---- 常量（与 spec 一致） ----
NAIP_COLLECTION = "USDA/NAIP/DOQQ"
BANDS = ["R", "G", "B", "N"]
FIRE_NAME = "CAMP"
FIRE_DATE = "2018-11-08"
GSD = 0.5998800239952009
DRIVE_FOLDER = "camp_full_fire_naip"
PHASES = ("before_2018", "after_2020")
# 时间窗严格以起火日为界（filterDate 右端 exclusive）
PHASE_WINDOWS = {
    "before_2018": ("2017-11-01", "2018-11-08"),
    "after_2020": ("2018-11-08", "2021-01-01"),
}
BBOX_TOL_M = 1e-3          # 与 download_full_fire_naip.plan_cells 的漂移容差一致
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CELLS_JSON = REPO_ROOT / "data/raw/naip_full/cells.json"
DEFAULT_GPKG = REPO_ROOT / "data/raw/mtbs_boundaries.gpkg"
DEFAULT_MANIFEST = REPO_ROOT / "data/raw/naip_full/gee_drive_manifest.json"
DEFAULT_STATE = REPO_ROOT / "data/raw/naip_full/gee_task_state.json"


def load_cells_doc(doc: dict) -> dict:
    """校验 cells.json 结构（schema_version/grid/cells 必备字段），原样返回。"""
    if doc.get("schema_version") != 1:
        raise ValueError(f"schema_version 不支持: {doc.get('schema_version')} != 1")
    grid = doc.get("grid") or {}
    for k in ("bbox_3857", "cell_size_m", "gsd", "rows", "cols"):
        if k not in grid:
            raise ValueError(f"grid 缺少字段: {k}")
    cells = doc.get("cells") or []
    expect = grid["rows"] * grid["cols"]
    if len(cells) != expect:
        raise ValueError(f"cells 数量 {len(cells)} != rows*cols {expect}")
    for c in cells:
        for k in ("id", "r", "c", "bounds_3857", "width_px", "height_px"):
            if k not in c:
                raise ValueError(f"cell {c.get('id')} 缺少字段: {k}")
    return doc


# CAMP 500m 缓冲网格既知 bbox（cells.json grid.bbox_3857 的锚定值，防运行时文件被改）
GRID_BBOX_CAMP_3857 = (
    -13556745.842912376, 4807280.54941062, -13508410.38639051, 4851604.0359647665,
)


def assert_grid_matches_perimeter(doc: dict, gpkg_path: Path, buffer_m: float = 500.0,
                                  tol: float = BBOX_TOL_M) -> None:
    """火场边界重算 3857 bbox/行列数，与 cells.json 断言一致（防网格漂移）。"""
    from scripts.download_full_fire_naip import compute_fire_bbox
    grid = doc["grid"]
    bbox = compute_fire_bbox(str(gpkg_path), fire_name=doc.get("fire_name", FIRE_NAME),
                             buffer_m=buffer_m)
    for a, b, label in zip(bbox, grid["bbox_3857"], "xmin ymin xmax ymax".split()):
        if abs(a - b) > tol:
            raise AssertionError(
                f"cells.json bbox 漂移（{label}）: 重算 {a} vs 清单 {b}（tol={tol}m）")
    rows = math.ceil((bbox[3] - bbox[1]) / grid["cell_size_m"])
    cols = math.ceil((bbox[2] - bbox[0]) / grid["cell_size_m"])
    if (rows, cols) != (grid["rows"], grid["cols"]):
        raise AssertionError(f"行列数不一致: 重算 {rows}x{cols} vs 清单 {grid['rows']}x{grid['cols']}")


def _ms_to_date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def check_dates(scenes: list[dict], phase: str, fire_epoch_ms: int) -> dict:
    """纯函数：断言该格源景全部位于起火日的正确一侧，返回 provenance 记录。

    scenes: [{"id": str, "time_ms": int}]。任何违规抛 ValueError（调用方跳过该格，
    绝不静默导出错误时相）。
    """
    if not scenes:
        raise ValueError("无 NAIP 覆盖")
    is_before = phase.startswith("before")
    bad = [s for s in scenes if (s["time_ms"] >= fire_epoch_ms) == is_before]
    if bad:
        raise ValueError(
            f"时相违规: {phase} 含起火日{'后' if is_before else '前'}拍摄的场景 "
            f"{[s['id'] for s in bad]}")
    return {
        "timing_class": "pre_fire" if is_before else "post_fire",
        "timing_basis": "system:time_start",
        "source_scene_ids": sorted(s["id"] for s in scenes),
        "acquisition_dates": sorted(_ms_to_date(s["time_ms"]) for s in scenes),
    }


def build_export_config(cell: dict, phase: str, gsd: float = GSD,
                        folder: str = DRIVE_FOLDER) -> dict:
    """构造 toDrive 导出参数。dimensions+crsTransform 锁定网格（无 region/scale，
    边缘格用 cells.json 的实际像素数），origin=格左上角。
    fileDimensions=8448（256 的倍数、≥8335、≤10000）防止单文件超限被 EE 自动切片改名。"""
    xmin, _ymin, _xmax, ymax = cell["bounds_3857"]
    name = f"{FIRE_NAME.lower()}_r{cell['r']:02d}_c{cell['c']:02d}_{phase}"
    return {
        "description": name,
        "fileNamePrefix": name,
        "folder": folder,
        "crs": "EPSG:3857",
        "crsTransform": [gsd, 0.0, xmin, 0.0, -gsd, ymax],
        "dimensions": f"{cell['width_px']}x{cell['height_px']}",
        "maxPixels": 10_000_000_000,
        "fileDimensions": 8448,
    }
