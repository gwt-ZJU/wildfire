# -*- coding: utf-8 -*-
"""512m 瓦片位置栅格映射到火场：B瓦片(红) / U瓦片(蓝) / 负样本瓦片(灰) + 火场边界。"""
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from shapely.geometry import box as sbox

ROOT = r"K:\code\global_wildfire"
FIRE = "CA_2018_CAMP"
eco = pd.read_parquet(os.path.join(ROOT, "wui_fire_2012_2022", "matched", "usgs_points_wui_matched_eco.parquet"))
pts = eco[eco.Fire_ID == FIRE]
per = gpd.read_file(os.path.join(ROOT, "wui_fire_2012_2022", "perimeters", "fire_perimeters_2012_2022.gpkg"), layer="perimeters_2012_2022")
per = per[per.Fire_ID == FIRE]
buf = gpd.read_file(os.path.join(ROOT, "wui_fire_2012_2022", "perimeters", "fire_perimeters_2012_2022.gpkg"), layer="buffered_2400m")
buf = buf[buf.Fire_ID == FIRE]
buf_poly = buf.geometry.iloc[0]

minx, miny, maxx, maxy = buf.total_bounds
mid_lat = np.radians((miny + maxy) / 2)
DLAT = 512.0 / 111320.0
DLON = 512.0 / (111320.0 * np.cos(mid_lat))

# 栅格: 512m 对齐（锚定在整数格网）
i0, i1 = int(np.floor(minx / DLON)), int(np.ceil(maxx / DLON))
j0, j1 = int(np.floor(miny / DLAT)), int(np.ceil(maxy / DLAT))
tiles = {"B": [], "U": [], "neg": []}
for i in range(i0, i1):
    for j in range(j0, j1):
        x0, y0 = i * DLON, j * DLAT
        cell = sbox(x0, y0, x0 + DLON, y0 + DLAT)
        if not cell.intersects(buf_poly):
            continue
        inside = pts[(pts.lon >= x0) & (pts.lon < x0 + DLON) &
                     (pts.lat >= y0) & (pts.lat < y0 + DLAT)]
        nB, nU = (inside.bldg_cond == "B").sum(), (inside.bldg_cond == "U").sum()
        if nB > 0:
            tiles["B"].append((x0, y0, nB, nU))
        elif nU > 0:
            tiles["U"].append((x0, y0, 0, nU))
        else:
            tiles["neg"].append((x0, y0, 0, 0))

fig, ax = plt.subplots(figsize=(13, 11), dpi=130)
for cls, color, alpha in (("neg", "#CCCCCC", 0.35), ("U", "#4C72B0", 0.55), ("B", "#d62728", 0.55)):
    for (x0, y0, nB, nU) in tiles[cls]:
        ax.add_patch(Rectangle((x0, y0), DLON, DLAT, facecolor=color, edgecolor="none", alpha=alpha))
buf.boundary.plot(ax=ax, color="#333333", linewidth=1.0)
per.boundary.plot(ax=ax, color="black", linewidth=2.0)
nB = len(tiles["B"]); nU = len(tiles["U"]); nN = len(tiles["neg"])
nBpts = sum(t[2] for t in tiles["B"]); nUpts = sum(t[3] for t in tiles["U"]) + sum(t[3] for t in tiles["B"])
ax.set_title(f"{FIRE} — 512m training-tile grid (512x512px @1m)\n"
             f"B tiles: {nB}  |  U tiles: {nU}  |  negative tiles: {nN}  |  points: B={nBpts} U={nUpts}",
             fontsize=12)
ax.set_xlim(minx, maxx); ax.set_ylim(miny, maxy)
ax.set_aspect(1 / np.cos(mid_lat))
ax.set_xlabel("lon"); ax.set_ylabel("lat")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[
    Patch(facecolor="#d62728", alpha=0.55, label=f"B tile (contains burned pts) n={nB}"),
    Patch(facecolor="#4C72B0", alpha=0.55, label=f"U tile (unburned pts only) n={nU}"),
    Patch(facecolor="#CCCCCC", alpha=0.35, label=f"negative tile (no points) n={nN}"),
    Line2D([], [], color="black", lw=2, label="fire perimeter"),
    Line2D([], [], color="#333333", lw=1, label="perimeter + 2.4km buffer"),
], loc="lower right", fontsize=9)
plt.tight_layout()
out = os.path.join(ROOT, "wui_fire_2012_2022", "viz", "camp_512_tile_grid.png")
plt.savefig(out)
print("saved:", out)
print(f"tiles: B={nB}, U={nU}, neg={nN}, total={nB+nU+nN}")
