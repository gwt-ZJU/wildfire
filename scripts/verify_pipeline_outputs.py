# -*- coding: utf-8 -*-
"""verify_pipeline_outputs.py — verification-before-completion harness for the WUI-fire pipeline.

Checks every persisted artifact against the acceptance criteria in the design doc
(docs/superpowers/specs/2026-12-08-wui-fire-2012-2022-matching-design.md §5).
Runs in seconds on persisted files only (no recompute). Exit code 1 on any FAIL.

Usage: python -I verify_pipeline_outputs.py [--strict]
  --strict: SKIP (artifact not yet produced) also fails.
"""
import os, sys, json
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.geometry import Point
from shapely.strtree import STRtree

ROOT = r"K:\code\global_wildfire\wui_fire_2012_2022"
PERIM = os.path.join(ROOT, "perimeters", "fire_perimeters_2012_2022.gpkg")
SUBSET = os.path.join(ROOT, "wui", "wui_blocks_2012_2022_subset.gpkg")
F2B = os.path.join(ROOT, "wui", "fire_to_blocks.csv")
MATCH_PQ = os.path.join(ROOT, "matched", "usgs_points_wui_matched.parquet")
MATCH_GPKG = os.path.join(ROOT, "matched", "usgs_points_wui_matched.gpkg")
STATS = os.path.join(ROOT, "matched", "wui_match_stats.json")
N_POINTS_EXPECTED = 932223

STRICT = "--strict" in sys.argv
results = []   # (name, ok|FAIL|SKIP, detail)

def check(name, cond, detail=""):
    if cond:
        results.append((name, "PASS", detail))
        print(f"  [PASS] {name} {detail}")
    else:
        results.append((name, "FAIL", detail))
        print(f"  [FAIL] {name} {detail}")

# ---------- 1. perimeters ----------
print("=== 1. perimeters ===")
if not os.path.exists(PERIM):
    print("  [SKIP] perimeters gpkg 不存在"); results.append(("perimeters", "SKIP" if not STRICT else "FAIL", ""))
else:
    per = gpd.read_file(PERIM, layer="perimeters_2012_2022")
    check("perimeters 数量=254", len(per) == 254, f"(got {len(per)})")
    check("perimeters Year∈[2012,2022]", per["Year"].between(2012, 2022).all(), "")
    check("perimeters CRS=4326", str(per.crs).startswith("EPSG:4326"), f"(got {per.crs})")
    buf = gpd.read_file(PERIM, layer="buffered_2400m")
    check("buffered_2400m 数量=254", len(buf) == 254, f"(got {len(buf)})")

# ---------- 2. WUI subset ----------
print("=== 2. WUI subset ===")
if not os.path.exists(SUBSET):
    print("  [SKIP] subset gpkg 不存在"); results.append(("subset", "SKIP" if not STRICT else "FAIL", ""))
else:
    sub = gpd.read_file(SUBSET)
    check("subset CRS=4326", str(sub.crs).startswith("EPSG:4326"), f"(got {sub.crs})")
    check("subset 无重复 BLK20", sub["BLK20"].is_unique, f"(n={len(sub)})")
    if os.path.exists(F2B):
        f2b = pd.read_csv(F2B)
        check("fire_to_blocks 唯一 BLK20 数 == subset 数", f2b["BLK20"].nunique() == len(sub),
              f"(f2b={f2b['BLK20'].nunique()}, subset={len(sub)})")
        check("每个火场≥1区块", f2b.groupby("Fire_ID").size().min() >= 1, "")
        # 源数据特征: WF_perims 中 CA_2021_RIVER 有 2 条边界多边形（同一 Fire_ID），
        # 故 254 features = 253 唯一 Fire_ID。映射表应含全部 253 个唯一 Fire_ID。
        check("253 个唯一火场都在映射表", f2b["Fire_ID"].nunique() == 253, f"(got {f2b['Fire_ID'].nunique()})")
        per_ids = set(gpd.read_file(PERIM, layer="perimeters_2012_2022")["Fire_ID"])
        check("映射表 Fire_ID 集合 == 边界唯一 Fire_ID 集合", set(f2b["Fire_ID"]) == per_ids,
              f"(diff={per_ids ^ set(f2b['Fire_ID'])})")
    else:
        print("  [SKIP] fire_to_blocks.csv 不存在")
    # sample: 200 random blocks must intersect >=1 buffered polygon
    rng = np.random.default_rng(0)
    idx = rng.choice(len(sub), size=min(200, len(sub)), replace=False)
    bufs = gpd.read_file(PERIM, layer="buffered_2400m").geometry.values
    tree = STRtree(bufs)
    bad = 0
    for i in idx:
        g = sub.geometry.iloc[i]
        if not any(bufs[j].intersects(g) for j in tree.query(g)):
            bad += 1
    check("抽样200区块均与≥1缓冲多边形相交", bad == 0, f"(bad={bad})")
    # 原始几何策略允许无效几何存在，但必须与 geom_invalid 标记一致
    inv = sub["geom_invalid"].astype(int).values if "geom_invalid" in sub.columns else np.zeros(len(sub), dtype=int)
    mismatch = sum(1 for i in idx if (not sub.geometry.iloc[i].is_valid) != bool(inv[i]))
    check("抽样200区块 is_valid 与 geom_invalid 标记一致", mismatch == 0, f"(mismatch={mismatch})")

# ---------- 3. matched outputs ----------
print("=== 3. matched ===")
if not os.path.exists(MATCH_PQ):
    print("  [SKIP] matched parquet 未产出"); results.append(("matched", "SKIP" if not STRICT else "FAIL", ""))
else:
    res = pd.read_parquet(MATCH_PQ)
    check("匹配行数 == 932223", len(res) == N_POINTS_EXPECTED, f"(got {len(res)})")
    cols = list(res.columns)
    low = {c.lower() for c in cols}
    check("无大小写不敏感重复列", len(low) == len(cols), "")
    if "match_method" in cols:
        vc = res["match_method"].value_counts().to_dict()
        rate = vc.get("contains", 0) / max(len(res), 1)
        check("contains 匹配率 > 0.99", rate > 0.99, f"(rate={rate:.4f}, dist={vc})")
    else:
        check("match_method 列存在", False, "")
    check("WUI_CLASS 取值合法", set(res["WUI_CLASS"].dropna()) <= set(sub["WUICLASS2020"].dropna()) | set(sub["WUICLASS2010"].dropna()),
          f"(unexpected={set(res['WUI_CLASS'].dropna()) - set(sub['WUICLASS2020'].dropna()) - set(sub['WUICLASS2010'].dropna())})")
    if os.path.exists(STATS):
        st = json.load(open(STATS))
        check("stats JSON 可解析", True, f"(contains={st.get('match_method', {}).get('contains')})")
    # spot check: sample contains-matched points whose block is valid, re-verify contains
    sub = gpd.read_file(SUBSET)
    inv_flag = sub["geom_invalid"].astype(int).values if "geom_invalid" in sub.columns else [0] * len(sub)
    blk = {b: (g, iv) for b, g, iv in zip(sub["BLK20"], sub.geometry, inv_flag)}
    rng = np.random.default_rng(7)
    cand = res[res["match_method"] == "contains"]
    samp = cand.sample(min(20, len(cand)), random_state=7)
    bad = 0; tested = 0
    for _, r in samp.iterrows():
        g, iv = blk.get(r["BLK20"], (None, 0))
        if g is None or iv:
            continue
        tested += 1
        try:
            if not g.contains(Point(r["lon"], r["lat"])):
                bad += 1
        except Exception:
            bad += 1
    check("抽检contains点均在所属区块内(有效区块)", bad == 0 and tested >= 5, f"(bad={bad}, tested={tested})")

# ---------- summary ----------
n_fail = sum(1 for _, s, _ in results if s == "FAIL")
n_skip = sum(1 for _, s, _ in results if s == "SKIP")
print(f"\n==== 总计: {len(results)} 项检查, FAIL={n_fail}, SKIP={n_skip} ====")
sys.exit(1 if n_fail else 0)
