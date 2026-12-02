"""Full-fire (CAMP) NAIP downloader: grid the buffered fire bbox into cells and
fetch one before/after NAIP pair per cell from the CDFW ImageServer.

沿用已验证 2km/5km 下载器的模式（ImageServer exportImage + 1km 级子格导出 +
拼装 + 断点续传），泛化到 N×M 子格（EPSG:3857）：

- 网格化：bbox -> --cell-size 米的 rows×cols 格（边缘格裁剪到 bbox）；
- 每格×每年：格再切成 <=1667 px 的子格（服务端对更大导出返回 HTTP 500），
  逐子格请求 NAIP_{year}_4Band/ImageServer，校验后缓存在 _work/，全部就绪
  后拼装为单幅 4 波段 GeoTIFF（原子替换）；
- 断点续传：cells.json 是唯一状态文件——已完成（rasterio 结构校验通过）的
  格跳过，中断格复用已缓存的子格；
- --dry-run 只算网格并写 cells.json 清单，零网络请求。

产物（供 src/preprocess.build_full_fire 消费）：
    {out_dir}/cells.json                          # 每格 bounds/状态/日期
    {out_dir}/{r:02d}_{c:02d}/before.tif|after.tif|metadata.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import requests
from affine import Affine
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PERIMETER_GPKG = REPO_ROOT / "data" / "raw" / "mtbs_boundaries.gpkg"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "raw" / "naip_full"

# 与 camp_10km / build_combined 完全一致的输出网格（5km = 8335 px）
DEFAULT_GSD = 0.5998800239952009
SUBTILE_MAX_PX = 1667  # ImageServer 已验证的最大导出边长（3334 会 500）
CA_IMAGE_SERVICE = (
    "https://gis.wildfire.ca.gov/images/rest/services/"
    "Base_Remote_Sensing/NAIP_{year}_4Band/ImageServer"
)
CELL_DIR_RE = re.compile(r"^(\d{2})_(\d{2})$")
CELLS_SPEC_RE = re.compile(r"^r(\d+):r(\d+),c(\d+):c(\d+)$")


# ---------------------------------------------------------------- 基础设施


def make_session() -> requests.Session:
    retry = Retry(
        total=5, connect=5, read=5, backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update({"User-Agent": "global-wildfire-fullfire-naip/1.0"})
    return session


def log_factory(log_path: Path):
    logger = logging.getLogger("full_fire_naip")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- bbox 与网格


def parse_bbox_csv(text: str) -> tuple[float, float, float, float]:
    parts = [v.strip() for v in text.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--bbox-csv 需要 XMIN,YMIN,XMAX,YMAX，得到: {text!r}")
    xmin, ymin, xmax, ymax = (float(v) for v in parts)
    if not (xmin < xmax and ymin < ymax):
        raise ValueError(f"bbox 无效（需 xmin<xmax 且 ymin<ymax）: {text!r}")
    return (xmin, ymin, xmax, ymax)


def compute_fire_bbox(gpkg_path, fire_name: str = "CAMP", buffer_m: float = 500.0):
    """火边界 gpkg -> EPSG:3857 下 buffer 后的整体 bbox（行列 0 在最北/最西）。"""
    import geopandas as gpd

    try:
        g = gpd.read_file(gpkg_path, layer="mtbs_boundaries")
    except Exception:
        g = gpd.read_file(gpkg_path)
    g = g[g["fire_name"] == fire_name]
    if g.empty:
        raise RuntimeError(f"perimeter gpkg 中没有 fire_name={fire_name!r} 的记录")
    g = g.to_crs("EPSG:3857")
    union = g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.unary_union
    xmin, ymin, xmax, ymax = union.buffer(buffer_m).bounds
    return (xmin, ymin, xmax, ymax)


def cell_pixel_size(cell_size_m: float, gsd: float) -> int:
    px = int(round(cell_size_m / gsd))
    if px <= 0:
        raise ValueError(f"cell_size/gsd 必须为正像素，得到 {cell_size_m}/{gsd}")
    return px


def make_grid(bbox, cell_size_m: float, gsd: float) -> list[dict]:
    """bbox -> rows×cols 子格（r=0 在最北行，c=0 在最西列，边缘格裁剪）。"""
    xmin, ymin, xmax, ymax = bbox
    cols = max(1, math.ceil((xmax - xmin) / cell_size_m))
    rows = max(1, math.ceil((ymax - ymin) / cell_size_m))
    cells = []
    for r in range(rows):
        ytop = ymax - r * cell_size_m
        ybot = max(ymin, ytop - cell_size_m)
        for c in range(cols):
            xleft = xmin + c * cell_size_m
            xright = min(xmax, xleft + cell_size_m)
            cells.append({
                "id": f"{r:02d}_{c:02d}", "r": r, "c": c,
                "bounds_3857": [xleft, ybot, xright, ytop],
                "width_px": max(1, int(round((xright - xleft) / gsd))),
                "height_px": max(1, int(round((ytop - ybot) / gsd))),
                "status": "pending", "error": None, "before": None, "after": None,
            })
    return cells


def subtile_splits(n_px: int, cap: int = SUBTILE_MAX_PX) -> list[tuple[int, int]]:
    """把 n_px 像素轴切成 ceil(n/cap) 块（每块 <=cap，大小相差 <=1，无缝覆盖）。"""
    if n_px <= 0:
        raise ValueError(f"n_px 必须为正，得到 {n_px}")
    if cap <= 0:
        raise ValueError(f"cap 必须为正，得到 {cap}")
    n_chunks = max(1, math.ceil(n_px / cap))
    base, rem = divmod(n_px, n_chunks)
    splits, start = [], 0
    for i in range(n_chunks):
        end = start + base + (1 if i < rem else 0)
        splits.append((start, end))
        start = end
    assert splits[-1][1] == n_px and all(b - a <= cap for a, b in splits)
    return splits


def parse_cells_spec(spec: str, rows: int, cols: int) -> tuple[int, int, int, int]:
    """解析 'r0:r3,c0:c5'（闭区间）-> (r0, r1, c0, c1)，越界/乱序抛 ValueError。"""
    m = CELLS_SPEC_RE.match(spec.strip())
    if not m:
        raise ValueError(f"--cells 需要 rA:rB,cA:cB 格式（闭区间），得到: {spec!r}")
    r0, r1, c0, c1 = (int(v) for v in m.groups())
    if not (r0 <= r1 < rows and c0 <= c1 < cols):
        raise ValueError(f"--cells {spec!r} 超出网格范围 rows={rows}, cols={cols}")
    return (r0, r1, c0, c1)


# ---------------------------------------------------------------- cells.json 清单与续传


def tif_valid(path, width: int, height: int, count: int = 4) -> bool:
    try:
        with rasterio.open(path) as src:
            return src.count == count and src.width == width and src.height == height
    except Exception:
        return False


def cell_pair_valid(out_dir: Path, cell: dict) -> bool:
    cdir = Path(out_dir) / cell["id"]
    return (
        tif_valid(cdir / "before.tif", cell["width_px"], cell["height_px"])
        and tif_valid(cdir / "after.tif", cell["width_px"], cell["height_px"])
    )


def plan_cells(out_dir, bbox, cell_size_m: float, gsd: float, *,
               fire_name: str = "CAMP", fire_date: str = "2018-11-08",
               before_year: int = 2018, after_year: int = 2020,
               before_date: str = "2018-07-18", after_date: str = "2020-07-09",
               subtile_max_px: int = SUBTILE_MAX_PX) -> dict:
    """构建（或按同网格参数复用）cells.json 文档并写盘；保留既有格状态。

    网格参数（bbox/cell_size/gsd）不一致时拒绝静默覆盖，保护断点续传状态。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = make_grid(bbox, cell_size_m, gsd)
    doc = {
        "schema_version": 1,
        "fire_name": fire_name,
        "fire_date": fire_date,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "grid": {
            "bbox_3857": [float(v) for v in bbox],
            "cell_size_m": float(cell_size_m),
            "gsd": float(gsd),
            "cell_px": cell_pixel_size(cell_size_m, gsd),
            "rows": max(c["r"] for c in cells) + 1,
            "cols": max(c["c"] for c in cells) + 1,
            "nominal_acquisition_dates": {"before": before_date, "after": after_date},
        },
        "source": {
            "service_template": CA_IMAGE_SERVICE,
            "before_year": int(before_year),
            "after_year": int(after_year),
            "subtile_max_px": int(subtile_max_px),
            "note": "nominal_acquisition_dates 为该火场 NAIP 对的公认采集日（已核实），"
                    "逐格真实采集日见各格 metadata.json",
        },
        "cells": cells,
    }
    manifest = out_dir / "cells.json"
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        old_g, new_g = old.get("grid", {}), doc["grid"]
        compatible = (
            all(abs(a - b) <= 1e-3 for a, b in zip(old_g.get("bbox_3857", []), new_g["bbox_3857"]))
            and len(old_g.get("bbox_3857", [])) == 4
            and abs(float(old_g.get("cell_size_m", -1)) - new_g["cell_size_m"]) < 1e-9
            and abs(float(old_g.get("gsd", -1)) - new_g["gsd"]) < 1e-12
        )
        if not compatible:
            raise RuntimeError(
                f"{manifest} 已存在且网格参数不一致（bbox/cell_size/gsd 必须完全相同才能续传）；"
                "如需重新规划请先移动或删除该文件"
            )
        old_status = {c["id"]: c for c in old.get("cells", [])}
        for cell in doc["cells"]:
            prev = old_status.get(cell["id"])
            if prev:
                cell["status"] = prev.get("status", "pending")
                cell["error"] = prev.get("error")
                cell["before"] = prev.get("before")
                cell["after"] = prev.get("after")
    write_json_atomic(manifest, doc)
    return doc


def pending_cells(doc: dict, out_dir) -> list[dict]:
    """待下载格：状态非 done，或状态为 done 但双期文件缺失/结构不符（重新校验）。"""
    out_dir = Path(out_dir)
    return [c for c in doc["cells"] if not (c["status"] == "done" and cell_pair_valid(out_dir, c))]


# ---------------------------------------------------------------- 下载与拼装


def export_url(service_url: str, bounds, width: int, height: int) -> str:
    xmin, ymin, xmax, ymax = bounds
    params = {
        "bbox": f"{xmin},{ymin},{xmax},{ymax}",
        "bboxSR": 3857,
        "size": f"{width},{height}",
        "imageSR": 3857,
        "format": "tiff",
        "pixelType": "U8",
        "interpolation": "RSP_NearestNeighbor",
        "f": "image",
    }
    return requests.Request("GET", f"{service_url}/exportImage", params=params).prepare().url


def fetch_subtile(session, url: str, path: Path, width: int, height: int,
                  timeout: int, max_retries: int, logger) -> None:
    """下载单个 ImageServer 子格导出（流式 + 重试退避 + 结构校验）。"""
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            with session.get(url, timeout=timeout, stream=True) as response:
                response.raise_for_status()
                content_type = response.headers.get("Content-Type", "")
                if "image" not in content_type and "tiff" not in content_type:
                    raise RuntimeError(f"unexpected content type: {content_type}")
                with path.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            stream.write(chunk)
            if not tif_valid(path, width, height):
                raise RuntimeError(f"invalid subtile: bands/size mismatch at {path}")
            return
        except Exception as exc:
            last_error = exc
            path.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(min(2 ** (attempt - 1), 12))
    raise RuntimeError(f"subtile failed after {max_retries} attempts ({url}): {last_error}")


def output_profile(cell: dict, gsd: float) -> dict:
    xmin, ymin, xmax, ymax = cell["bounds_3857"]
    return {
        "driver": "GTiff",
        "width": cell["width_px"], "height": cell["height_px"], "count": 4,
        "dtype": "uint8", "crs": "EPSG:3857",
        "transform": Affine(gsd, 0.0, xmin, 0.0, -gsd, ymax),
        "nodata": 0, "compress": "DEFLATE", "predictor": 2,
        "tiled": True, "blockxsize": 256, "blockysize": 256, "BIGTIFF": "IF_SAFER",
    }


def download_cell_year(session, out_dir: Path, cell: dict, period: str, year: int,
                       gsd: float, subtile_max_px: int, timeout: int, max_retries: int,
                       logger) -> dict:
    """下载单格单期：子格请求 -> 校验缓存 -> 拼装 -> 原子写出 {period}.tif。"""
    target = out_dir / cell["id"] / f"{period}.tif"
    if tif_valid(target, cell["width_px"], cell["height_px"]):
        logger.info("REUSE cell=%s period=%s", cell["id"], period)
        return {"naip_year": int(year), "file": f"{cell['id']}/{period}.tif",
                "bytes": target.stat().st_size, "status": "existing"}

    xmin, ymin, xmax, ymax = cell["bounds_3857"]
    width, height = cell["width_px"], cell["height_px"]
    work = out_dir / "_work" / cell["id"] / period
    work.mkdir(parents=True, exist_ok=True)
    service = CA_IMAGE_SERVICE.format(year=year)
    row_splits = subtile_splits(height, subtile_max_px)
    col_splits = subtile_splits(width, subtile_max_px)

    for ri, (r0, r1) in enumerate(row_splits):
        for ci, (c0, c1) in enumerate(col_splits):
            sub_w, sub_h = c1 - c0, r1 - r0
            sub_bounds = (xmin + c0 * gsd, ymax - r1 * gsd, xmin + c1 * gsd, ymax - r0 * gsd)
            tile_path = work / f"r{ri:02d}_c{ci:02d}.tif"
            if tif_valid(tile_path, sub_w, sub_h):
                continue  # 断点续传：已缓存子格跳过
            url = export_url(service, sub_bounds, sub_w, sub_h)
            fetch_subtile(session, url, tile_path, sub_w, sub_h, timeout, max_retries, logger)
            logger.info("SUBTILE cell=%s %s r%d c%d (%dx%d)",
                        cell["id"], period, ri, ci, sub_w, sub_h)

    assembled = np.zeros((4, height, width), dtype="uint8")
    mask = np.zeros((height, width), dtype=bool)
    for ri, (r0, r1) in enumerate(row_splits):
        for ci, (c0, c1) in enumerate(col_splits):
            with rasterio.open(work / f"r{ri:02d}_c{ci:02d}.tif") as src:
                assembled[:, r0:r1, c0:c1] = src.read()
                mask[r0:r1, c0:c1] = src.dataset_mask() > 0
    partial = target.with_suffix(".partial.tif")
    with rasterio.open(partial, "w", **output_profile(cell, gsd)) as dst:
        dst.write(assembled)
        dst.write_mask(mask.astype("uint8") * 255)
        dst.update_tags(
            fire_name=cell.get("fire_name", "CAMP"), naip_year=int(year), period=period,
            cell_id=cell["id"],
            roi_bounds_3857=",".join(str(v) for v in cell["bounds_3857"]),
            source_service=service, gsd=f"{gsd:.10f}",
            output_grid_note="ImageServer subtiles assembled on the full-fire cell grid",
        )
    partial.replace(target)
    for stale in work.glob("*.tif"):
        stale.unlink(missing_ok=True)
    valid_pct = 100.0 * float(mask.mean())
    logger.info("ASSEMBLED cell=%s %s year=%d coverage=%.2f%% MB=%.2f",
                cell["id"], period, year, valid_pct, target.stat().st_size / 1e6)
    return {
        "naip_year": int(year), "file": f"{cell['id']}/{period}.tif",
        "bytes": target.stat().st_size, "status": "downloaded",
        "valid_output_pixel_pct": round(valid_pct, 3),
        "subtile_grid": [len(row_splits), len(col_splits)],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def download_cell(session, out_dir: Path, cell: dict, doc: dict, args, logger) -> None:
    src = doc["source"]
    dates = doc["grid"].get("nominal_acquisition_dates", {})
    for period, year, date in (
        ("before", src["before_year"], dates.get("before")),
        ("after", src["after_year"], dates.get("after")),
    ):
        entry = download_cell_year(
            session, out_dir, cell, period, year, doc["grid"]["gsd"],
            src.get("subtile_max_px", SUBTILE_MAX_PX), args.timeout, args.max_retries, logger,
        )
        entry["acquisition_date_nominal"] = date
        cell[period] = entry
    meta = {
        "cell_id": cell["id"], "r": cell["r"], "c": cell["c"],
        "bounds_3857": cell["bounds_3857"],
        "width_px": cell["width_px"], "height_px": cell["height_px"],
        "before": cell["before"], "after": cell["after"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(out_dir / cell["id"] / "metadata.json", meta)
    cell["status"] = "done"
    cell["error"] = None


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bbox-csv", default=None,
                   help="直接给 EPSG:3857 bbox: XMIN,YMIN,XMAX,YMAX（与 --from-perimeter-gpkg 二选一）")
    p.add_argument("--from-perimeter-gpkg", default=str(DEFAULT_PERIMETER_GPKG),
                   help="火边界 gpkg（默认 data/raw/mtbs_boundaries.gpkg，仓库相对）")
    p.add_argument("--fire-name", default="CAMP")
    p.add_argument("--buffer-m", type=float, default=500.0, help="火边界外扩 buffer（米）")
    p.add_argument("--cell-size", type=float, default=5000.0, help="子格边长（米，默认 5km）")
    p.add_argument("--gsd", type=float, default=DEFAULT_GSD,
                   help="输出网格分辨率（米/px，默认与 camp_10km 一致的 5000/8335）")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p.add_argument("--fire-date", default="2018-11-08")
    p.add_argument("--before-year", type=int, default=2018)
    p.add_argument("--after-year", type=int, default=2020)
    p.add_argument("--before-date", default="2018-07-18",
                   help="火前一期 NAIP 公认采集日（名义值，写入 cells.json）")
    p.add_argument("--after-date", default="2020-07-09",
                   help="火后一期 NAIP 公认采集日（名义值，写入 cells.json）")
    p.add_argument("--dry-run", action="store_true", help="只算网格与清单，不发起任何网络请求")
    p.add_argument("--cells", default=None,
                   help="只处理格子子集，如 r0:r3,c0:c5（闭区间，支持分段跑）")
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--max-retries", type=int, default=5)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.bbox_csv:
        bbox = parse_bbox_csv(args.bbox_csv)
    else:
        bbox = compute_fire_bbox(args.from_perimeter_gpkg, args.fire_name, args.buffer_m)

    doc = plan_cells(
        out_dir, bbox, args.cell_size, args.gsd,
        fire_name=args.fire_name, fire_date=args.fire_date,
        before_year=args.before_year, after_year=args.after_year,
        before_date=args.before_date, after_date=args.after_date,
    )
    grid = doc["grid"]
    if args.cells:
        r0, r1, c0, c1 = parse_cells_spec(args.cells, grid["rows"], grid["cols"])
        targets = [c for c in doc["cells"] if r0 <= c["r"] <= r1 and c0 <= c["c"] <= c1]
    else:
        targets = list(doc["cells"])
    pending_ids = {id(c) for c in pending_cells(doc, out_dir)}
    todo = [c for c in targets if id(c) in pending_ids]
    width_m = bbox[2] - bbox[0]
    height_m = bbox[3] - bbox[1]

    def summary(done: int, pending: int, failed: int) -> str:
        return json.dumps({
            "status": "complete" if (pending == 0 and failed == 0) else "incomplete",
            "out_dir": str(out_dir),
            "bbox_3857": [round(v, 3) for v in bbox],
            "bbox_area_km2": round(width_m * height_m / 1e6, 2),
            "rows": grid["rows"], "cols": grid["cols"], "cell_size_m": grid["cell_size_m"],
            "cells_total": len(targets), "done": done, "pending": pending, "failed": failed,
        }, ensure_ascii=False, indent=2)

    if args.dry_run:
        todo_ids = {id(c) for c in todo}
        done = sum(c["status"] == "done" and id(c) not in todo_ids for c in targets)
        out = json.loads(summary(done, len(todo), sum(c["status"] == "failed" for c in targets)))
        out["status"] = "dry_run"
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    logger = log_factory(out_dir / "download.log")
    logger.info("START bbox=%s cell=%.0fm grid=%dx%d cells=%d todo=%d",
                [round(v, 2) for v in bbox], grid["cell_size_m"],
                grid["rows"], grid["cols"], len(targets), len(todo))
    session = make_session()
    failed = 0
    for i, cell in enumerate(todo, start=1):
        try:
            download_cell(session, out_dir, cell, doc, args, logger)
        except Exception as exc:  # 单格失败不阻断整体，状态落盘后续跑
            cell["status"] = "failed"
            cell["error"] = f"{type(exc).__name__}: {exc}"
            failed += 1
            logger.error("FAILED cell=%s %s", cell["id"], cell["error"])
        finally:
            write_json_atomic(out_dir / "cells.json", doc)  # 逐格落盘，支持断点续传
        logger.info("PROGRESS %d/%d cell=%s status=%s", i, len(todo), cell["id"], cell["status"])

    done = sum(1 for c in targets if c["status"] == "done" and cell_pair_valid(out_dir, c))
    still_pending = len(targets) - done - failed
    print(summary(done, still_pending, failed))
    logger.info("FINISH done=%d pending=%d failed=%d", done, still_pending, failed)
    return 0 if (still_pending == 0 and failed == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
