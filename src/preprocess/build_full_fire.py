"""泛化 build_combined 到 N×M 子格：全火场（CAMP 621.7 km²）数据集构建。

与 build_combined 的差异（其余切片/点提取/统计语义逐字复用其函数）：
- 迭代 data/raw/naip_full/cells.json（丢失时扫目录回退）里全部完成子格对
  {r:02d}_{c:02d}/before.tif + after.tif（由 scripts/download_full_fire_naip.py 产出）；
- tile_id 加格前缀 c{r:02d}_{c:02d}_（防不同格 row0/col0 撞名）；
- tile_index 的 cx/cy 记全局像素坐标 = 格内局部坐标 + r/c×cell_px 偏移
  （cell_px = cell_size_m/gsd，5km 格即 8335）——跨格 500m 块 id 零混叠，
  杜绝跨格空间泄漏（关键不变量，tests/test_full_fire.py 配测）；
- 划分同 500m 块规则（split_by_block.assign_splits），写 block_splits_full.json。

用法（仓库根执行）：
    python -m src.preprocess.build_full_fire --config configs/camp_full.yaml \
        --cells-json data/raw/naip_full/cells.json
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.windows import Window
from shapely.geometry import box

from src.preprocess.align_and_tile import (
    build_tile_origins,
    load_perimeter,
    pixel_to_world,
    world_to_pixel,
)
from src.preprocess.build_combined import extract_camp_points
from src.preprocess.split_by_block import assign_splits

DEFAULT_CELLS_JSON = "data/raw/naip_full/cells.json"


def cell_pixel_offset(r: int, c: int, cell_px: int) -> tuple[int, int]:
    """格 (r,c) 在全火场全局像素网格中的 (row_off, col_off)。"""
    return r * cell_px, c * cell_px


def global_center(local_cx: float, local_cy: float, r: int, c: int, cell_px: int):
    """格内局部 tile 中心 -> 全局像素坐标（跨格块 id 零混叠的偏移来源）。"""
    row_off, col_off = cell_pixel_offset(r, c, cell_px)
    return local_cx + col_off, local_cy + row_off


def _read_cell_meta(cell_dir):
    with rasterio.open(os.path.join(cell_dir, "before.tif")) as src:
        return {
            "width_px": src.width, "height_px": src.height,
            "bounds": tuple(src.bounds), "gsd": src.res[0],
        }


def iter_cells(cells_json: str | os.PathLike) -> list[dict]:
    """迭代所有可构建子格（status==done 且双期 tif 齐全），按 (r,c) 排序。

    cells.json 存在时：cell_px/gsd/bbox 取自 grid 元数据（精确）；
    丢失时扫 {r:02d}_{c:02d}/ 目录回退，cell_px 取各格最大边长（满格为主时的
    合理启发式，扫描模式会在日志中提示）。
    """
    cells_json = os.fspath(cells_json)
    cells = []
    if os.path.exists(cells_json):
        doc = json.loads(open(cells_json, encoding="utf-8").read())
        g = doc["grid"]
        cell_px = int(round(g["cell_size_m"] / g["gsd"]))
        base = os.path.dirname(os.path.abspath(cells_json))
        for c in doc["cells"]:
            cdir = os.path.join(base, c["id"])
            if c["status"] != "done":
                continue
            if not (os.path.exists(os.path.join(cdir, "before.tif"))
                    and os.path.exists(os.path.join(cdir, "after.tif"))):
                continue
            cells.append({**c, "dir": cdir,
                          "before": os.path.join(cdir, "before.tif"),
                          "after": os.path.join(cdir, "after.tif"),
                          "cell_px": cell_px, "gsd": g["gsd"],
                          "grid_bbox": g["bbox_3857"]})
        return sorted(cells, key=lambda c: (c["r"], c["c"]))

    base = os.path.dirname(os.path.abspath(cells_json)) or "."
    print(f"[build_full_fire] {cells_json} 不存在，回退扫描目录 {base}")
    import re

    for name in sorted(os.listdir(base)):
        m = re.match(r"^(\d{2})_(\d{2})$", name)
        cdir = os.path.join(base, name)
        if not m or not (os.path.exists(os.path.join(cdir, "before.tif"))
                         and os.path.exists(os.path.join(cdir, "after.tif"))):
            continue
        meta = _read_cell_meta(cdir)
        cells.append({"id": name, "r": int(m.group(1)), "c": int(m.group(2)),
                      "dir": cdir, "before": os.path.join(cdir, "before.tif"),
                      "after": os.path.join(cdir, "after.tif"),
                      "width_px": meta["width_px"], "height_px": meta["height_px"],
                      "bounds_3857": list(meta["bounds"]), **{k: meta[k] for k in ("bounds", "gsd")}})
    if not cells:
        raise RuntimeError(f"在 {base} 下未找到任何含双期 tif 的子格目录")
    cell_px = max(c["width_px"] for c in cells)
    gsd = cells[0]["gsd"]
    for c in cells:
        c["cell_px"] = cell_px
        c["gsd"] = gsd
    print(f"[build_full_fire] 扫描模式：{len(cells)} 格，cell_px={cell_px}（启发式）")
    return sorted(cells, key=lambda c: (c["r"], c["c"]))


def process_cell(cell, cfg, perim, pts, cell_px, gsd):
    """单格切片：与 build_combined.process_region 同语义，tile_id 加格前缀、cx/cy 记全局。"""
    p, t = cfg["paths"], cfg["tiling"]
    size, stride = t["tile_size"], t["stride"]
    out_tiles = os.path.join(p["out_dir"], "tiles")
    out_ann = os.path.join(p["out_dir"], "annotations")
    os.makedirs(out_tiles, exist_ok=True)
    os.makedirs(out_ann, exist_ok=True)

    rows, kept = [], 0
    band_sum = np.zeros(8)
    band_sqsum = np.zeros(8)
    npix = 0
    with rasterio.open(cell["before"]) as rb, rasterio.open(cell["after"]) as ra:
        assert rb.bounds == ra.bounds and rb.res == ra.res, "pre/post 网格未对齐"
        assert abs(rb.res[0] - gsd) < 1e-9, f"格 {cell['id']} 的 gsd={rb.res[0]} 与清单 {gsd} 不一致"
        bounds, H, W = rb.bounds, rb.height, rb.width
        px, py = world_to_pixel(pts.x.values, pts.y.values, bounds, gsd)
        prefix = f"c{cell['r']:02d}_{cell['c']:02d}"
        for row0, col0 in build_tile_origins(W, H, size, stride):
            wx0, wy1 = pixel_to_world(col0, row0, bounds, gsd)
            wx1, wy0 = pixel_to_world(col0 + size, row0 + size, bounds, gsd)
            if not perim.intersects(box(min(wx0, wx1), min(wy0, wy1), max(wx0, wx1), max(wy0, wy1))):
                continue
            pre = rb.read(window=Window(col0, row0, size, size))
            post = ra.read(window=Window(col0, row0, size, size))
            if pre.std() == 0 and post.std() == 0:
                continue  # 全黑无效块
            tile_id = f"{prefix}_r{row0:05d}_c{col0:05d}"
            np.savez_compressed(os.path.join(out_tiles, f"{tile_id}.npz"), pre=pre, post=post)

            m = (px >= col0) & (px < col0 + size) & (py >= row0) & (py < row0 + size)
            ann = {"tile_id": tile_id, "row0": int(row0), "col0": int(col0),
                   "points": [[float(px[i] - col0), float(py[i] - row0), int(pts.label.iloc[i])]
                              for i in np.nonzero(m)[0]]}
            with open(os.path.join(out_ann, f"{tile_id}.json"), "w", encoding="utf-8") as f:
                json.dump(ann, f)
            g_cx, g_cy = global_center(col0 + size / 2, row0 + size / 2, cell["r"], cell["c"], cell_px)
            rows.append({"tile_id": tile_id, "row0": row0, "col0": col0,
                         "cx": g_cx, "cy": g_cy,
                         "n_points": int(m.sum()),
                         "n_damaged": int(pts.label.iloc[np.nonzero(m)[0]].sum())})
            kept += 1
            both = np.concatenate([pre, post]).astype(np.float64)
            band_sum += both.reshape(8, -1).sum(1)
            band_sqsum += (both ** 2).reshape(8, -1).sum(1)
            npix += size * size
    return rows, band_sum, band_sqsum, npix


def main(config="configs/camp_full.yaml", cells_json=DEFAULT_CELLS_JSON):
    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p, sp = cfg["paths"], cfg["split"]
    os.makedirs(f"{p['out_dir']}/tiles", exist_ok=True)
    os.makedirs(f"{p['out_dir']}/annotations", exist_ok=True)

    cells = iter_cells(cells_json)
    if not cells:
        raise RuntimeError("没有可构建的子格（cells.json 全部 pending 或目录为空）")
    gsd = cells[0]["gsd"]
    cell_px = cells[0]["cell_px"]
    assert all(c["gsd"] == gsd and c["cell_px"] == cell_px for c in cells), "格间 gsd/cell_px 不一致"

    # 1. 点提取（全火场 bbox，一次写入）：bbox 取网格元数据或格 bounds 的并集
    xs = [c["grid_bbox"][0] for c in cells] if "grid_bbox" in cells[0] else [c["bounds"][0] for c in cells]
    ys = [c["grid_bbox"][1] for c in cells] if "grid_bbox" in cells[0] else [c["bounds"][1] for c in cells]
    xe = [c["grid_bbox"][2] for c in cells] if "grid_bbox" in cells[0] else [c["bounds"][2] for c in cells]
    ye = [c["grid_bbox"][3] for c in cells] if "grid_bbox" in cells[0] else [c["bounds"][3] for c in cells]
    full_bbox = (min(xs), min(ys), max(xe), max(ye))
    usgs_gpkg = p.get("usgs_points_gpkg", "data/raw/usgs_inside_mtbs.gpkg")
    df = extract_camp_points(usgs_gpkg, bounds=full_bbox, fire_name=p.get("fire_name", "CAMP"))
    df.to_parquet(f"{p['out_dir']}/points.parquet", index=False)
    print(f"points: {len(df)} (B={int((df.label == 1).sum())}, U={int((df.label == 0).sum())}) "
          f"-> {p['out_dir']}/points.parquet")

    # 2. 逐格切片（共用火边界 + buffer；cx/cy 已是全局坐标）
    perim = load_perimeter(p["fire_perimeter_gpkg"], p["fire_name"]).buffer(cfg["tiling"]["perimeter_buffer_m"])
    all_rows, band_sum, band_sqsum, npix = [], np.zeros(8), np.zeros(8), 0
    for i, cell in enumerate(cells, start=1):
        rows, bs, bss, npx = process_cell(cell, cfg, perim, df, cell_px, gsd)
        all_rows.extend(rows)
        band_sum += bs
        band_sqsum += bss
        npix += npx
        print(f"[{i}/{len(cells)}] cell {cell['id']}: kept {len(rows)} tiles, "
              f"{sum(r['n_points'] for r in rows)} point-instances")

    # 3. 汇总 tile_index + 跨格累计 stats
    idx = pd.DataFrame(all_rows)
    idx.to_csv(f"{p['out_dir']}/tile_index.csv", index=False)
    mean = band_sum / npix
    std = np.sqrt(np.maximum(band_sqsum / npix - mean ** 2, 0.0))
    stats = {"band_mean": mean.tolist(), "band_std": std.tolist(),
             "n_tiles": len(idx), "n_points_total": int(idx.n_points.sum()),
             "n_cells": len(cells), "gsd": gsd, "cell_px": cell_px}
    with open(f"{p['out_dir']}/stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # 4. 500m 块划分（block_px = 500/gsd，cx/cy 已是全局 -> 跨格块 id 无混叠）
    block_px = sp["block_size_m"] / gsd
    idx["split"] = assign_splits(idx, block_px,
                                 (sp["ratios"]["train"], sp["ratios"]["val"], sp["ratios"]["test"]),
                                 sp["seed"])
    idx.to_csv(f"{p['out_dir']}/tile_index.csv", index=False)
    os.makedirs(p["splits_dir"], exist_ok=True)
    summary = idx.groupby("split").agg(tiles=("tile_id", "count"),
                                       points=("n_points", "sum"),
                                       damaged=("n_damaged", "sum")).to_dict("index")
    with open(f"{p['splits_dir']}/block_splits_full.json", "w", encoding="utf-8") as f:
        json.dump({"seed": sp["seed"], "block_size_m": sp["block_size_m"],
                   "block_size_px": block_px,
                   "splits": idx.groupby("split")["tile_id"].apply(list).to_dict(),
                   "summary": summary}, f, indent=2)

    # 5. 汇总表
    print(f"total: {len(idx)} tiles, {int(idx.n_points.sum())} point-instances "
          f"({int(idx.n_damaged.sum())} damaged) from {len(cells)} cells")
    print(pd.DataFrame(summary).T.to_string())
    print("band_mean:", np.round(mean, 1).tolist())
    print("band_std:", np.round(std, 1).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/camp_full.yaml")
    ap.add_argument("--cells-json", default=DEFAULT_CELLS_JSON)
    args = ap.parse_args()
    main(config=args.config, cells_json=args.cells_json)
