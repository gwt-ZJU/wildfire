# -*- coding: utf-8 -*-
"""可视化单个火场的映射结果：边界 + 缓冲 + WUI 区块(按组着色) + USGS 点(B红/U蓝)。"""
import sys, os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.sampling.core import wui_group

FIRE = "CA_2018_CAMP"
ROOT = r"K:\code\global_wildfire"
eco = pd.read_parquet(os.path.join(ROOT, "wui_fire_2012_2022", "matched", "usgs_points_wui_matched_eco.parquet"))
pts = eco[eco.Fire_ID == FIRE]
per = gpd.read_file(os.path.join(ROOT, "wui_fire_2012_2022", "perimeters", "fire_perimeters_2012_2022.gpkg"), layer="perimeters_2012_2022")
per = per[per.Fire_ID == FIRE]
buf = gpd.read_file(os.path.join(ROOT, "wui_fire_2012_2022", "perimeters", "fire_perimeters_2012_2022.gpkg"), layer="buffered_2400m")
buf = buf[buf.Fire_ID == FIRE]
sub = gpd.read_file(os.path.join(ROOT, "wui_fire_2012_2022", "wui", "wui_blocks_2012_2022_subset.gpkg"))
sub["wui_g"] = sub["WUICLASS2020"].map(wui_group)

minx, miny, maxx, maxy = buf.total_bounds
blocks = sub.cx[minx:maxx, miny:maxy]
buf_poly = buf.geometry.iloc[0]
blocks = blocks[blocks.intersects(buf_poly)].copy()

n_pts = len(pts)
n_B = (pts.bldg_cond == "B").sum()
pts_s = pts.sample(min(3000, n_pts), random_state=0)

fig, ax = plt.subplots(figsize=(13, 11), dpi=130)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
palette = {"Interface": "#4C72B0", "Intermix": "#55A868", "非WUI居住": "#C44E52", "无人/水域": "#DDCC77"}
handles = []
for g, c in palette.items():
    blk = blocks[blocks.wui_g == g]
    if len(blk):
        blk.plot(ax=ax, color=c, edgecolor="none", alpha=0.35)
        handles.append(Patch(facecolor=c, alpha=0.5, label=f"WUI block: {g} (n={len(blk)})"))
buf.boundary.plot(ax=ax, color="#333333", linewidth=1.0)
per.boundary.plot(ax=ax, color="black", linewidth=1.8)
handles += [
    Line2D([], [], color="black", linewidth=1.8, label="Fire perimeter"),
    Line2D([], [], color="#333333", linewidth=1.0, label="Perimeter + 2.4km buffer"),
]
b = pts_s[pts_s.bldg_cond == "B"]
u = pts_s[pts_s.bldg_cond == "U"]
ax.scatter(b.lon, b.lat, s=5, c="#d62728", edgecolors="none", zorder=5)
ax.scatter(u.lon, u.lat, s=5, c="#225EA8", edgecolors="none", zorder=4)
handles += [
    Line2D([], [], marker="o", linestyle="", color="#d62728", markersize=5, label=f"Burned (n={n_B:,})"),
    Line2D([], [], marker="o", linestyle="", color="#225EA8", markersize=5, label=f"Unburned (n={n_pts-n_B:,})"),
]
ax.set_aspect(1 / np.cos(np.radians((miny + maxy) / 2)))
ax.set_title(f"{FIRE} — USGS points x WUI blocks (points sampled {len(pts_s):,}/{n_pts:,})")
ax.set_xlabel("lon"); ax.set_ylabel("lat")
ax.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.9)
plt.tight_layout()
out = os.path.join(ROOT, "wui_fire_2012_2022", "viz")
os.makedirs(out, exist_ok=True)
png = os.path.join(out, f"{FIRE}_mapping_preview.png")
plt.savefig(png)
print(f"saved: {png}")
print(f"points={n_pts:,} (B={n_B:,})  blocks={len(blocks):,}")
print("blocks by WUI group:")
print(blocks.wui_g.value_counts().to_string())
