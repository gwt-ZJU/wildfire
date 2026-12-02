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
