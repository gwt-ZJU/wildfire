# -*- coding: utf-8 -*-
"""切真实 512x512 训练样本预览：Camp 灾前(2018)/灾后(2020) NAIP 影像 + USGS 点叠加。"""
import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"K:\code\global_wildfire"
PRE = os.path.join(ROOT, "camp_before_after_5km", "before", "camp_naip_2018_5km_4band.tif")
POST = os.path.join(ROOT, "camp_before_after_5km", "after", "camp_naip_2020_5km_4band.tif")
SIZE = 512

eco = pd.read_parquet(os.path.join(ROOT, "wui_fire_2012_2022", "matched", "usgs_points_wui_matched_eco.parquet"))
pts = eco[eco.Fire_ID == "CA_2018_CAMP"].copy()
tf = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
pts["mx"], pts["my"] = zip(*pts.apply(lambda r: tf.transform(r.lon, r.lat), axis=1))

# 选 3 个最密的 ~307m 格网单元作为样本窗口（512px @ 0.6m），单元间至少 ~660m 间距保证不同街区
pts["cell"] = (pts.lon * 2000).round().astype(int).astype(str) + "_" + (pts.lat * 2000).round().astype(int).astype(str)
top = pts.groupby("cell").size().sort_values(ascending=False)
windows = []
centers = []
for c in top.index:
    sub = pts[pts.cell == c]
    lon, lat = sub.lon.mean(), sub.lat.mean()
    if all(abs(lon - a) > 0.006 or abs(lat - b) > 0.006 for a, b in centers):
        windows.append((lon, lat, c))
        centers.append((lon, lat))
    if len(windows) >= 3:
        break

with rasterio.open(PRE) as pre, rasterio.open(POST) as post:
    gt = pre.transform
    fig, axes = plt.subplots(3, 2, figsize=(12, 18), dpi=110)
    for k, (clon, clat, c) in enumerate(windows):
        cx, cy = tf.transform(clon, clat)
        col, row = (cx - gt.c) / gt.a, (cy - gt.f) / gt.e   # gt: a=E, e=N(负), c/f=origin
        col, row = int(col - SIZE / 2), int(row - SIZE / 2)
        col = max(0, min(col, pre.width - SIZE))
        row = max(0, min(row, pre.height - SIZE))
        x0 = gt.c + col * gt.a
        x1 = gt.c + (col + SIZE) * gt.a
        y1 = gt.f + row * gt.e
        y0 = gt.f + (row + SIZE) * gt.e
        win_pts = pts[(pts.mx >= min(x0, x1)) & (pts.mx <= max(x0, x1)) &
                      (pts.my >= min(y0, y1)) & (pts.my <= max(y0, y1))]
        nB, nU = (win_pts.bldg_cond == "B").sum(), (win_pts.bldg_cond == "U").sum()
        for j, (src, label) in enumerate(((pre, "PRE 2018"), (post, "POST 2020"))):
            img = src.read(window=Window(col, row, SIZE, SIZE))[:3]
            img = np.transpose(img, (1, 2, 0)).astype(np.float32)
            lo, hi = np.percentile(img, 2), np.percentile(img, 98)
            img = np.clip((img - lo) / (hi - lo), 0, 1)
            ax = axes[k][j]
            ax.imshow(img)
            for _, p in win_pts.iterrows():
                px = (p.mx - gt.c) / gt.a - col
                py = (p.my - gt.f) / gt.e - row
                ax.plot(px, py, marker="o", ms=7,
                        mfc="none" if p.bldg_cond == "U" else "red",
                        mec="red" if p.bldg_cond == "B" else "blue",
                        mew=1.5, ls="")
            ax.set_xlim(0, SIZE); ax.set_ylim(SIZE, 0)
            ax.set_title(f"window{k+1} {label}  B={nB} U={nU}", fontsize=10)
            ax.axis("off")
    fig.suptitle("Camp Fire — real 512x512 training samples (60cm NAIP, RGBN->RGB, 2-98% stretch)\n"
                 "red ring = burned point, blue ring = unburned point", fontsize=12)
    plt.tight_layout()
    out_dir = os.path.join(ROOT, "wui_fire_2012_2022", "viz")
    out = os.path.join(out_dir, "camp_512_samples_preview.png")
    plt.savefig(out, bbox_inches="tight")
    print("saved:", out)
    for k, (clon, clat, c) in enumerate(windows):
        print(f"window{k+1}: center=({clon:.5f},{clat:.5f})")
