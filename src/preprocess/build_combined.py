"""合并南北两个相接 5km ROI 为 5x10km 数据集（camp_10km）。

与 align_and_tile.main 的差异（其余切片/统计语义逐字复用其函数）：
- 点源改为 usgs_inside_mtbs.gpkg（Albers，需 to_crs 3857），取合并 bounds 内 CAMP 点；
- tile_id 加区前缀 n_/s_（防两区 row0/col0 撞名）；
- tile_index 的 cy 用全局坐标（南区 + 8335 行），杜绝跨区 500m 块 id 混叠泄漏；
- 划分调用 split_by_block.assign_splits，但写盘逻辑在本脚本实现（其 main 绑定 default.yaml）。
"""
import argparse
import json
import os

import geopandas as gpd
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
from src.preprocess.split_by_block import assign_splits

GSD = 0.5998800239952009  # 与两区栅格一致
ROI_HEIGHT_PX = 8335      # 单个 5km ROI 的像素高 = 南区全局行号偏移
USGS_GPKG = "K:/code/global_wildfire/data/mtbs_matched/usgs_inside_mtbs.gpkg"
COMBINED_BOUNDS = (-13539000.0, 4830000.0, -13534000.0, 4840000.0)
REGIONS = {  # key 即 tile_id 前缀；南区在北区正下方
    "n": {
        "before_tif": "K:/code/global_wildfire/camp_before_after_5km/before/camp_naip_2018_5km_4band.tif",
        "after_tif": "K:/code/global_wildfire/camp_before_after_5km/after/camp_naip_2020_5km_4band.tif",
    },
    "s": {
        "before_tif": "K:/code/global_wildfire/camp_south_5km/before/camp_naip_2018_5km_4band.tif",
        "after_tif": "K:/code/global_wildfire/camp_south_5km/after/camp_naip_2020_5km_4band.tif",
    },
}


def global_cy(region, cy_local):
    """区局部 tile 中心行 -> 全局行坐标（南区整体下移一个 ROI 高度）。"""
    return cy_local + (ROI_HEIGHT_PX if region == "s" else 0)


def extract_camp_points(gpkg_path, bounds=COMBINED_BOUNDS, fire_name="CAMP"):
    """usgs gpkg (Albers) -> 合并 bounds 内 CAMP 点 DataFrame(usgs_id, fire_id, x, y, label)。"""
    g = gpd.read_file(gpkg_path)
    g = g[g["fire_name"] == fire_name].to_crs("EPSG:3857")
    x, y = g.geometry.x.values, g.geometry.y.values
    m = (x >= bounds[0]) & (x <= bounds[2]) & (y >= bounds[1]) & (y <= bounds[3])
    g = g[m]
    n = len(g)
    return pd.DataFrame({
        "usgs_id": [f"camp_usgs_{i:05d}" for i in range(n)],  # 原表无唯一点 id 列，按行号构造
        "fire_id": g["Fire_ID"].values,
        "x": g.geometry.x.values,
        "y": g.geometry.y.values,
        "label": (g["bldg_cond"] == "B").astype(int).values,  # B=1 damaged, U=0 intact
    }).reset_index(drop=True)


def process_region(region, cfg, perim):
    """单区切片：与 align_and_tile.main 同语义，tile_id 加区前缀、cy 记全局。"""
    p, t = cfg["paths"], cfg["tiling"]
    size, stride = t["tile_size"], t["stride"]
    out_tiles = f"{p['out_dir']}/tiles"
    out_ann = f"{p['out_dir']}/annotations"

    pts = pd.read_parquet(f"{p['out_dir']}/points.parquet")
    rows, kept = [], 0
    band_sum = np.zeros(8)
    band_sqsum = np.zeros(8)
    npix = 0
    with rasterio.open(REGIONS[region]["before_tif"]) as rb, \
            rasterio.open(REGIONS[region]["after_tif"]) as ra:
        assert rb.bounds == ra.bounds and rb.res == ra.res, "pre/post 网格未对齐"
        bounds, H, W = rb.bounds, rb.height, rb.width
        px, py = world_to_pixel(pts.x.values, pts.y.values, bounds, GSD)
        for row0, col0 in build_tile_origins(W, H, size, stride):
            wx0, wy1 = pixel_to_world(col0, row0, bounds, GSD)
            wx1, wy0 = pixel_to_world(col0 + size, row0 + size, bounds, GSD)
            if not perim.intersects(box(min(wx0, wx1), min(wy0, wy1), max(wx0, wx1), max(wy0, wy1))):
                continue
            pre = rb.read(window=Window(col0, row0, size, size))
            post = ra.read(window=Window(col0, row0, size, size))
            if pre.std() == 0 and post.std() == 0:
                continue  # 全黑无效块
            tile_id = f"{region}_r{row0:05d}_c{col0:05d}"
            np.savez_compressed(f"{out_tiles}/{tile_id}.npz", pre=pre, post=post)

            m = (px >= col0) & (px < col0 + size) & (py >= row0) & (py < row0 + size)
            ann = {"tile_id": tile_id, "row0": int(row0), "col0": int(col0),
                   "points": [[float(px[i] - col0), float(py[i] - row0), int(pts.label.iloc[i])]
                              for i in np.nonzero(m)[0]]}
            with open(f"{out_ann}/{tile_id}.json", "w", encoding="utf-8") as f:
                json.dump(ann, f)
            rows.append({"tile_id": tile_id, "row0": row0, "col0": col0,
                         "cx": col0 + size / 2, "cy": global_cy(region, row0 + size / 2),
                         "n_points": int(m.sum()),
                         "n_damaged": int(pts.label.iloc[np.nonzero(m)[0]].sum())})
            kept += 1
            both = np.concatenate([pre, post]).astype(np.float64)
            band_sum += both.reshape(8, -1).sum(1)
            band_sqsum += (both ** 2).reshape(8, -1).sum(1)
            npix += size * size
    return rows, band_sum, band_sqsum, npix


def main(config="configs/camp_10km.yaml"):
    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p, sp = cfg["paths"], cfg["split"]
    os.makedirs(f"{p['out_dir']}/tiles", exist_ok=True)
    os.makedirs(f"{p['out_dir']}/annotations", exist_ok=True)

    # 1. 点提取（合并 bounds，南北一次写入）
    df = extract_camp_points(USGS_GPKG)
    df.to_parquet(f"{p['out_dir']}/points.parquet", index=False)
    print(f"points: {len(df)} (B={int((df.label == 1).sum())}, U={int((df.label == 0).sum())}) "
          f"-> {p['out_dir']}/points.parquet")

    # 2. 双区切片（共用火边界 + buffer）
    perim = load_perimeter(p["fire_perimeter_gpkg"], p["fire_name"]).buffer(cfg["tiling"]["perimeter_buffer_m"])
    all_rows, band_sum, band_sqsum, npix = [], np.zeros(8), np.zeros(8), 0
    for region in ("n", "s"):
        rows, bs, bss, npx = process_region(region, cfg, perim)
        all_rows.extend(rows)
        band_sum += bs
        band_sqsum += bss
        npix += npx
        print(f"region {region}: kept {len(rows)} tiles, "
              f"{sum(r['n_points'] for r in rows)} point-instances")

    # 3. 合并 tile_index + 跨两区累计 stats
    idx = pd.DataFrame(all_rows)
    idx.to_csv(f"{p['out_dir']}/tile_index.csv", index=False)
    mean = band_sum / npix
    std = np.sqrt(np.maximum(band_sqsum / npix - mean ** 2, 0.0))
    stats = {"band_mean": mean.tolist(), "band_std": std.tolist(),
             "n_tiles": len(idx), "n_points_total": int(idx.n_points.sum())}
    with open(f"{p['out_dir']}/stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # 4. 500m 块划分（block_px = 500/gsd，cy 已是全局 -> 块 id 无跨区混叠）
    block_px = sp["block_size_m"] / GSD
    idx["split"] = assign_splits(idx, block_px,
                                 (sp["ratios"]["train"], sp["ratios"]["val"], sp["ratios"]["test"]),
                                 sp["seed"])
    idx.to_csv(f"{p['out_dir']}/tile_index.csv", index=False)
    os.makedirs(p["splits_dir"], exist_ok=True)
    summary = idx.groupby("split").agg(tiles=("tile_id", "count"),
                                       points=("n_points", "sum"),
                                       damaged=("n_damaged", "sum")).to_dict("index")
    with open(f"{p['splits_dir']}/block_splits_10km.json", "w", encoding="utf-8") as f:
        json.dump({"seed": sp["seed"], "block_size_m": sp["block_size_m"],
                   "block_size_px": block_px,
                   "splits": idx.groupby("split")["tile_id"].apply(list).to_dict(),
                   "summary": summary}, f, indent=2)

    # 5. 汇总表
    print(f"total: {len(idx)} tiles, {int(idx.n_points.sum())} point-instances "
          f"({int(idx.n_damaged.sum())} damaged)")
    print(pd.DataFrame(summary).T.to_string())
    print("band_mean:", np.round(mean, 1).tolist())
    print("band_std:", np.round(std, 1).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/camp_10km.yaml")
    args = ap.parse_args()
    main(config=args.config)
