# -*- coding: utf-8 -*-
"""Spatial join matched USGS points (932,223) to EPA Omernik Level III ecoregions.

Outputs (K:\\code\\global_wildfire\\wui_fire_2012_2022\\matched\\):
  - usgs_points_wui_matched_eco.parquet   (matched parquet + NA_L1/L2/L3/US_L3 labels)
  - ecoregion_distribution.csv            (points per NA_L2 x state)
Verification: row count preserved, join rate > 99.9%, spot re-check inside assigned ecoregion.
"""
import os, time
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from shapely.strtree import STRtree

T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:6.1f}s]", *a, flush=True)

ROOT = r"K:\code\global_wildfire"
MATCH_PQ = os.path.join(ROOT, "wui_fire_2012_2022", "matched", "usgs_points_wui_matched.parquet")
ECO_SHP = os.path.join(ROOT, "us_data", "ecoregions", "us_eco_l3.shp")
OUT = os.path.join(ROOT, "wui_fire_2012_2022", "matched")

log("loading matched parquet ...")
res = pd.read_parquet(MATCH_PQ)
N = len(res)
log(f"points: {N}")

log("loading ecoregions ...")
eco = gpd.read_file(ECO_SHP)
# simplify in source CRS (meters): 100m tolerance is negligible vs 1:250k boundary accuracy
eco["geometry"] = eco.geometry.simplify(100, preserve_topology=True)
eco = eco.to_crs("EPSG:4326")
polys = eco.geometry.values
tree = STRtree(polys)
from shapely import prepared
preps = [prepared.prep(g) for g in polys]
eco_cols = ["NA_L1CODE", "NA_L1NAME", "NA_L2CODE", "NA_L2NAME", "NA_L3CODE", "NA_L3NAME", "US_L3CODE", "US_L3NAME"]
col_arrays = {c: eco[c].values for c in eco_cols}

log("point-in-polygon join ...")
labels = {c: [None] * N for c in eco_cols}
eco_idx = np.full(N, -1, dtype=int)
method = np.full(N, "unmatched", dtype=object)
n_contains = 0
n_nearest = 0
for i, (lon, lat) in enumerate(zip(res["lon"].values, res["lat"].values)):
    p = Point(lon, lat)
    hit = None
    is_contains = True
    for c in tree.query(p):
        try:
            if preps[c].contains(p):
                hit = c
                break
        except Exception:
            continue
    if hit is None:
        n = tree.nearest(p)
        if n is not None:
            hit = n
            is_contains = False
            n_nearest += 1
    if hit is not None:
        if is_contains:
            n_contains += 1
        eco_idx[i] = hit
        method[i] = "contains" if is_contains else "nearest"
        for col in eco_cols:
            labels[col][i] = col_arrays[col][hit]
    if (i + 1) % 200000 == 0:
        log(f"  {i+1}/{N}")

for col in eco_cols:
    res[col] = labels[col]
res["eco_match"] = method

n_unmatched = N - n_contains - n_nearest
log(f"join done: contains={n_contains} nearest={n_nearest} unmatched={n_unmatched}")
res.to_parquet(os.path.join(OUT, "usgs_points_wui_matched_eco.parquet"), index=False)

dist = (res.groupby(["NA_L2CODE", "NA_L2NAME", "state"]).size()
        .reset_index(name="n_points").sort_values("n_points", ascending=False))
dist.to_csv(os.path.join(OUT, "ecoregion_distribution.csv"), index=False)
print("\n按生态区 L2 x 州 的分布 (Top 25):")
print(dist.head(25).to_string(index=False))

# ---- verification ----
assert len(res) == N, "row count changed!"
assert (n_contains + n_nearest) / N > 0.999, f"eco join rate too low: {(n_contains + n_nearest)/N:.4f}"
rng = np.random.default_rng(11)
samp_idx = rng.choice(np.where(eco_idx != -1)[0], size=min(5, n_contains + n_nearest), replace=False)
for i in samp_idx:
    assert polys[eco_idx[i]].contains(Point(res["lon"].values[i], res["lat"].values[i])), f"eco spot check failed at row {i}"
log(f"verification passed: rows={N}, join rate={(n_contains+n_nearest)/N:.4f}, 5-point spot check OK")
