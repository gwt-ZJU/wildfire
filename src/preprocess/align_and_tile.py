"""双时相栅格对齐切片：火区 buffer 内 512x512 tile + 逐 tile 点标注 + 波段统计。"""
import json
import os

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.windows import Window
from shapely.geometry import box


def world_to_pixel(x, y, bounds, gsd):
    return (x - bounds[0]) / gsd, (bounds[3] - y) / gsd


def pixel_to_world(col, row, bounds=(-13539000.0, 4835000.0, -13534000.0, 4840000.0),
                   gsd=0.5998800239952009):
    return bounds[0] + col * gsd, bounds[3] - row * gsd


def tile_local_coords(col, row, row0, col0):
    return col - col0, row - row0  # (x_local, y_local)


def build_tile_origins(W, H, size, stride):
    def axis(n):
        starts = list(range(0, max(n - size, 0) + 1, stride))
        if starts[-1] != n - size:
            starts.append(n - size)  # 末块贴边
        return starts
    return [(r, c) for r in axis(H) for c in axis(W)]


def load_perimeter(gpkg, fire_name, target_crs="EPSG:3857"):
    g = gpd.read_file(gpkg, layer="mtbs_boundaries")
    g = g[g["fire_name"] == fire_name].to_crs(target_crs)
    assert len(g) == 1, f"expected 1 {fire_name} polygon, got {len(g)}"
    return g.geometry.iloc[0]


def main():
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p, t = cfg["paths"], cfg["tiling"]
    size, stride, buf = t["tile_size"], t["stride"], t["perimeter_buffer_m"]

    with rasterio.open(p["before_tif"]) as rb, rasterio.open(p["after_tif"]) as ra:
        assert rb.bounds == ra.bounds and rb.res == ra.res, "pre/post 网格未对齐"
        bounds, gsd, H, W = rb.bounds, rb.res[0], rb.height, rb.width
        pts = pd.read_parquet(f"{p['out_dir']}/points.parquet")
        px, py = world_to_pixel(pts.x.values, pts.y.values, bounds, gsd)

        perim = load_perimeter(p["fire_perimeter_gpkg"], p["fire_name"]).buffer(buf)
        origins = build_tile_origins(W, H, size, stride)

        out_tiles = f"{p['out_dir']}/tiles"
        out_ann = f"{p['out_dir']}/annotations"
        os.makedirs(out_tiles, exist_ok=True)
        os.makedirs(out_ann, exist_ok=True)

        rows, kept = [], 0
        band_sum = np.zeros(8)
        band_sqsum = np.zeros(8)
        npix = 0
        for row0, col0 in origins:
            wx0, wy1 = pixel_to_world(col0, row0, bounds, gsd)
            wx1, wy0 = pixel_to_world(col0 + size, row0 + size, bounds, gsd)
            if not perim.intersects(box(min(wx0, wx1), min(wy0, wy1), max(wx0, wy1), max(wy0, wy1))):
                continue
            pre = rb.read(window=Window(col0, row0, size, size))
            post = ra.read(window=Window(col0, row0, size, size))
            if pre.std() == 0 and post.std() == 0:
                continue  # 全黑无效块
            tile_id = f"r{row0:05d}_c{col0:05d}"
            np.savez_compressed(f"{out_tiles}/{tile_id}.npz", pre=pre, post=post)

            m = (px >= col0) & (px < col0 + size) & (py >= row0) & (py < row0 + size)
            ann = {"tile_id": tile_id, "row0": int(row0), "col0": int(col0),
                   "points": [[float(px[i] - col0), float(py[i] - row0), int(pts.label.iloc[i])]
                              for i in np.nonzero(m)[0]]}
            with open(f"{out_ann}/{tile_id}.json", "w", encoding="utf-8") as f:
                json.dump(ann, f)
            rows.append({"tile_id": tile_id, "row0": row0, "col0": col0,
                         "cx": col0 + size / 2, "cy": row0 + size / 2,
                         "n_points": int(m.sum()),
                         "n_damaged": int(pts.label.iloc[np.nonzero(m)[0]].sum())})
            kept += 1
            both = np.concatenate([pre, post]).astype(np.float64)
            band_sum += both.reshape(8, -1).sum(1)
            band_sqsum += (both ** 2).reshape(8, -1).sum(1)
            npix += size * size

    idx = pd.DataFrame(rows)
    idx.to_csv(f"{p['out_dir']}/tile_index.csv", index=False)
    mean = band_sum / npix
    std = np.sqrt(np.maximum(band_sqsum / npix - mean ** 2, 0.0))
    stats = {"band_mean": mean.tolist(), "band_std": std.tolist(),
             "n_tiles": kept, "n_points_total": int(idx.n_points.sum())}
    with open(f"{p['out_dir']}/stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"kept {kept} tiles, {idx.n_points.sum()} point-instances")
    print("band_mean:", np.round(mean, 1).tolist())
    print("band_std:", np.round(std, 1).tolist())
    qc_overlay(cfg, idx)


def qc_overlay(cfg, idx, n_samples=4):
    """抽样 tile 叠加 GT 点输出 QC 图，供人工核对标注是否贴合建筑。"""
    cand = idx[idx.n_points > 0]
    sample = cand.sample(min(n_samples, len(cand)), random_state=0)
    fig, axes = plt.subplots(len(sample), 2, figsize=(8, 4 * len(sample)), squeeze=False)
    for ax_row, (_, trec) in zip(axes, sample.iterrows()):
        d = np.load(f"{cfg['paths']['out_dir']}/tiles/{trec.tile_id}.npz")
        ann = json.load(open(f"{cfg['paths']['out_dir']}/annotations/{trec.tile_id}.json", encoding="utf-8"))
        for ax, key, title in zip(ax_row, ["pre", "post"], ["pre 2018", "post 2020"]):
            ax.imshow(np.transpose(d[key][:3], (1, 2, 0)))
            ax.set_title(f"{trec.tile_id} {title} n={trec.n_points}")
            ax.axis("off")
            for x, y, lab in ann["points"]:
                ax.plot(x, y, "o", mfc="none", mec="red" if lab else "lime", ms=12, mew=1.5)
    fig.savefig(f"{cfg['paths']['out_dir']}/qc_tiles.png", dpi=150, bbox_inches="tight")
    print("QC ->", f"{cfg['paths']['out_dir']}/qc_tiles.png")


if __name__ == "__main__":
    main()
