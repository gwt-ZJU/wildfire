# -*- coding: utf-8 -*-
"""Pipeline: 2012-2022 fire perimeters -> clip (select) WUI census blocks (2.4km buffer) -> map USGS points.

Plan A, parallelized: 254 fires split across N worker processes; each worker opens its own
ogr handle on the WUI GDB (handles are not shared across processes), uses the fast spatial
index (SetSpatialFilterRect), then exact-intersects blocks against the buffered perimeter.
"""
import os, sys, json, time
import multiprocessing as mp
import numpy as np
import pandas as pd
import geopandas as gpd
import fiona
import shapely
from shapely import ops
from shapely.geometry import Point, shape
from shapely.strtree import STRtree
from pyproj import Transformer
from osgeo import gdal, ogr

gdal.SetConfigOption("OGR_ORGANIZE_POLYGONS", "SKIP")

ROOT = r"K:\code\global_wildfire"
PERIMS_SHP = r"C:\Users\xzy\AppData\Local\Temp\usgs_perims_extract\WF_perims_2002_2022\WF_perims_2002_2022.shp"
PTS_SHP = r"C:\Users\xzy\AppData\Local\Temp\usgs_conus_pts_extract\CONUS_bldg_loss_pts_2002_2022\CONUS_bldg_loss_pts_2002_2022.shp"
GDB = os.path.join(ROOT, "us_data", "wui_v4", "CONUS_WUI_block_1990_2020_change_v4_gcs_na83.gdb")
OUT = os.path.join(ROOT, "wui_fire_2012_2022")
YEAR_LO, YEAR_HI = 2012, 2022
BUFFER_M = 2400.0
N_WORKERS = 6

BLOCK_STR = ["BLK20", "STATE", "fips",
             "WUICLASS1990", "WUICLASS2000", "WUICLASS2010", "WUICLASS2020"]
BLOCK_INT = ["WATER20", "POP2020", "HU2020", "OCCHU2020", "VACHU2020", "PUBFLAG",
             "HU1990", "HU2000", "HU2010", "BUFVEG",
             "WUIFLAG1990", "WUIFLAG2000", "WUIFLAG2010", "WUIFLAG2020"]
BLOCK_FLT = ["AWATER20PC", "POPDEN2020", "HUDEN2020", "OCCHUDEN2020", "VACHUDEN2020",
             "HUDEN1990", "HUDEN2000", "HUDEN2010",
             "VEG1992PC", "VEG2001PC", "VEG2011PC", "VEG2019PC"]
ALL_FIELDS = BLOCK_STR + BLOCK_INT + BLOCK_FLT

T0 = time.time()
def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

# ---------------- step 1: perimeters ----------------
def step_perimeters():
    per = gpd.read_file(PERIMS_SHP)
    per["Year"] = pd.to_numeric(per["Year"])
    per = per[(per["Year"] >= YEAR_LO) & (per["Year"] <= YEAR_HI)].copy()
    log(f"perimeters 2012-2022: {len(per)}")
    assert len(per) == 254, f"expected 254, got {len(per)}"
    # buffer in meters (source CRS is CONUS Albers, meters)
    buf = per.copy()
    buf["geometry"] = buf.geometry.buffer(BUFFER_M)
    # store both layers in WGS84 for portability
    per_wgs = per.to_crs("EPSG:4326")[["Fire_ID", "Incid_Name", "Year", "Ig_Date", "AreaKm2", "geometry"]]
    buf_wgs = buf.to_crs("EPSG:4326")[["Fire_ID", "Year", "geometry"]]
    # for worker intersection use EPSG:4269 (same as GDB)
    buf_4269 = buf.to_crs("EPSG:4269")
    os.makedirs(os.path.join(OUT, "perimeters"), exist_ok=True)
    per_wgs.to_file(os.path.join(OUT, "perimeters", "fire_perimeters_2012_2022.gpkg"),
                    layer="perimeters_2012_2022", driver="GPKG")
    buf_wgs.to_file(os.path.join(OUT, "perimeters", "fire_perimeters_2012_2022.gpkg"),
                    layer="buffered_2400m", driver="GPKG")
    tasks = [(r["Fire_ID"], r["geometry"].wkb) for _, r in buf_4269.iterrows()]
    log(f"perimeters saved; {len(tasks)} tasks ready")
    return tasks

# ---------------- step 2: parallel block extraction ----------------
G_TRANSFORMER = None   # set in worker initializer (per process)

def _worker_init():
    global G_TRANSFORMER
    gdal.SetConfigOption("OGR_ORGANIZE_POLYGONS", "SKIP")
    gdal.UseExceptions()
    G_TRANSFORMER = Transformer.from_crs("EPSG:4269", "EPSG:4326", always_xy=True)

def _to_shapely(g):
    """Robust ogr -> shapely: WKB first, GeoJSON fallback (WKB returns int error code on failure)."""
    try:
        wkb = g.ExportToWkb()
        if isinstance(wkb, (bytes, bytearray)):
            return shapely.from_wkb(bytes(wkb))
    except Exception:
        pass
    return shapely.from_geojson(g.ExportToJson())

def _repair(g):
    """Conservative repair — ONLY used when a predicate throws. Never used to replace stored geometry."""
    try:
        m = shapely.make_valid(g)
        if m.geom_type == "GeometryCollection":
            parts = [p for p in m.geoms if p.geom_type == "Polygon"]
            if parts:
                return shapely.MultiPolygon(parts) if len(parts) > 1 else parts[0]
            m = m.buffer(0)
        if m.geom_type in ("Polygon", "MultiPolygon") and not m.is_empty:
            return m
    except Exception:
        pass
    return None

def _worker_extract(task):
    fire_id, buf_wkb = task
    buf_poly = shapely.from_wkb(buf_wkb)
    ds = ogr.Open(GDB, 0)
    lyr = ds.GetLayer(0)
    ldefn = lyr.GetLayerDefn()
    idx = {f: ldefn.GetFieldIndex(f) for f in ALL_FIELDS}
    minx, miny, maxx, maxy = buf_poly.bounds
    lyr.SetSpatialFilterRect(minx, miny, maxx, maxy)
    lyr.ResetReading()
    out = []
    drop = {"decode_fail": 0, "empty": 0, "repair_fail": 0, "intersect_fail": 0}
    n_invalid = 0
    for f in lyr:
        g = f.GetGeometryRef()
        if g is None:
            continue
        try:
            gx = _to_shapely(g)
        except Exception:
            drop["decode_fail"] += 1
            continue
        if gx is None or gx.is_empty:
            drop["empty"] += 1
            continue
        invalid = not gx.is_valid
        test_g = gx
        if invalid:
            n_invalid += 1
            test_g = _repair(gx)          # repair only for the intersection test
            if test_g is None:
                drop["repair_fail"] += 1
                continue
        try:
            if not test_g.intersects(buf_poly):
                continue
        except Exception:
            drop["intersect_fail"] += 1
            continue
        gx_out = ops.transform(G_TRANSFORMER.transform, gx)   # transform ORIGINAL geometry
        rec = {}
        for name in BLOCK_STR:
            rec[name] = f.GetFieldAsString(idx[name]) if not f.IsFieldNull(idx[name]) else None
        for name in BLOCK_INT:
            rec[name] = f.GetFieldAsInteger(idx[name]) if not f.IsFieldNull(idx[name]) else None
        for name in BLOCK_FLT:
            rec[name] = f.GetFieldAsDouble(idx[name]) if not f.IsFieldNull(idx[name]) else None
        out.append((rec["BLK20"], gx_out.wkb, rec, int(invalid)))
    ds = None
    return fire_id, out, drop, n_invalid

def step_extract(tasks):
    log(f"parallel extraction: {len(tasks)} fires x {N_WORKERS} workers ...")
    ctx = mp.get_context("spawn")
    blk20_to_rec = {}          # BLK20 -> (wkb_4269, fields)
    fire_to_blocks = []        # (Fire_ID, BLK20)
    n_done = 0
    n_union = 0
    drop_tot = {"decode_fail": 0, "empty": 0, "repair_fail": 0, "intersect_fail": 0}
    n_invalid_tot = 0
    with ctx.Pool(N_WORKERS, initializer=_worker_init) as pool:
        for fire_id, recs, drop, n_invalid in pool.imap_unordered(_worker_extract, tasks, chunksize=1):
            n_done += 1
            for k in drop_tot:
                drop_tot[k] += drop[k]
            n_invalid_tot += n_invalid
            for blk20, wkb, rec, invalid in recs:
                fire_to_blocks.append((fire_id, blk20))
                if blk20 not in blk20_to_rec:
                    blk20_to_rec[blk20] = (wkb, rec, invalid)
                else:
                    # GDB contains duplicate BLK20 rows with DIFFERENT geometry (and sometimes
                    # different attributes). Union the geometries (full coverage) and keep the
                    # attributes of the variant with more housing units (the populated one).
                    wkb0, rec0, inv0 = blk20_to_rec[blk20]
                    if wkb0 != wkb:
                        g0 = shapely.from_wkb(wkb0)
                        g1 = shapely.from_wkb(wkb)
                        g = shapely.unary_union([g0, g1])
                        if g.geom_type == "GeometryCollection":
                            parts = [q for q in g.geoms if q.geom_type == "Polygon"]
                            g = shapely.MultiPolygon(parts) if len(parts) > 1 else (parts[0] if parts else g0)
                        hu0 = rec0.get("HU2020") or 0
                        hu1 = rec.get("HU2020") or 0
                        if hu1 > hu0:
                            rec0 = rec
                        blk20_to_rec[blk20] = (g.wkb, rec0, int(not g.is_valid))   # flag reflects final union geometry
                        n_union += 1
                    elif invalid and not inv0:
                        blk20_to_rec[blk20] = (wkb0, rec0, 1)
            if n_done % 25 == 0:
                log(f"  {n_done}/{len(tasks)} fires done, unique blocks so far: {len(blk20_to_rec)}")
    log(f"extraction done: {len(fire_to_blocks)} fire-block hits, {len(blk20_to_rec)} unique blocks")
    log(f"BLK20 duplicate-variant unions: {n_union}; dropped by cause: {drop_tot}; invalid-geometry blocks kept: {n_invalid_tot}")
    return blk20_to_rec, fire_to_blocks

# ---------------- step 3: merge + save subset ----------------
def step_save_subset(blk20_to_rec, fire_to_blocks):
    log("saving WUI subset ...")
    rows = []
    for blk20, (wkb, rec, invalid) in blk20_to_rec.items():
        r = dict(rec)
        r["BLK20"] = blk20
        r["geom_invalid"] = int(invalid)
        r["geometry"] = shapely.from_wkb(wkb)   # ORIGINAL geometry (never repaired)
        rows.append(r)
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")   # already 4326 (transformed in workers)
    os.makedirs(os.path.join(OUT, "wui"), exist_ok=True)
    try:
        gdf.to_file(os.path.join(OUT, "wui", "wui_blocks_2012_2022_subset.gpkg"),
                    layer="wui_blocks", driver="GPKG")
    except Exception as e:
        log(f"gpkg write failed on original geometry ({str(e)[:120]}); retrying with repaired invalid geoms")
        gdf2 = gdf.copy()
        for i, inv in enumerate(gdf2["geom_invalid"].values):
            if inv:
                rg = _repair(gdf2.geometry.iloc[i])
                if rg is not None:
                    gdf2.geometry.iloc[i] = rg
        gdf2.to_file(os.path.join(OUT, "wui", "wui_blocks_2012_2022_subset.gpkg"),
                     layer="wui_blocks", driver="GPKG")
    pd.DataFrame(fire_to_blocks, columns=["Fire_ID", "BLK20"]).to_csv(
        os.path.join(OUT, "wui", "fire_to_blocks.csv"), index=False)
    log(f"subset saved: {len(gdf)} blocks")
    return gdf

# ---------------- step 4: load + match USGS points ----------------
def step_match(subset_gdf):
    log("loading USGS points (filtered to 2012-2022 fires) ...")
    rows = []
    with fiona.open(PTS_SHP) as src:
        tf = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)   # match subset CRS (4326)
        for feat in src:
            p = feat["properties"]
            yr = int(p["fire_year"])
            if yr < YEAR_LO or yr > YEAR_HI:
                continue
            x, y = feat["geometry"]["coordinates"][0], feat["geometry"]["coordinates"][1]
            lon, lat = tf.transform(x, y)
            rows.append((p["Fire_ID"], p["fire_state"], yr, p["bldg_cond"], p["expos_type"], lon, lat))
    pts = pd.DataFrame(rows, columns=["Fire_ID", "state", "year", "bldg_cond", "expos_type", "lon", "lat"])
    log(f"points in 2012-2022 fires: {len(pts)} (unique fires: {pts.Fire_ID.nunique()})")

    polys = subset_gdf.geometry.values
    blk20s = subset_gdf["BLK20"].values
    invalid_flags = (subset_gdf["geom_invalid"].astype(int).values
                     if "geom_invalid" in subset_gdf.columns
                     else np.zeros(len(polys), dtype=int))
    fields_by_idx = {c: subset_gdf[c].values for c in ALL_FIELDS}
    tree = STRtree(polys)
    repair_cache = {}
    def repaired(i):
        if i not in repair_cache:
            repair_cache[i] = _repair(polys[i])
        return repair_cache[i]

    def decade_of(y):
        if y <= 2015: return "2010", "2011"
        return "2020", "2019"

    recs = []
    methods = {"contains": 0, "nearest": 0, "unmatched": 0}
    unmatched = []
    for j, row in pts.iterrows():
        p = Point(row.lon, row.lat)
        hit = None
        hit_is_contains = True
        for c in tree.query(p):
            ok = False
            try:
                ok = polys[c].contains(p)
            except Exception:
                ok = False
            if not ok and invalid_flags[c]:
                rg = repaired(c)
                if rg is not None:
                    try:
                        ok = rg.contains(p)
                    except Exception:
                        ok = False
            if ok:
                hit = c
                break
        if hit is None:
            n = tree.nearest(p)
            if n is not None:
                hit = n; hit_is_contains = False; methods["nearest"] += 1
            else:
                methods["unmatched"] += 1
                unmatched.append((row.Fire_ID, row.lon, row.lat))
                continue
        else:
            methods["contains"] += 1
        dec, vegyr = decade_of(row.year)
        rec = {
            "Fire_ID": row.Fire_ID, "state": row.state, "year": int(row.year),
            "bldg_cond": row.bldg_cond, "expos_type": row.expos_type,
            "lon": row.lon, "lat": row.lat,
            "BLK20": blk20s[hit],
            "match_method": "contains" if hit_is_contains else "nearest",
            "WUI_decade": dec,
            "WUI_CLASS": fields_by_idx[f"WUICLASS{dec}"][hit],
            "WUI_FLAG": fields_by_idx[f"WUIFLAG{dec}"][hit],
            "HU_DEN": fields_by_idx[f"HUDEN{dec}"][hit],
            "VEG_PC": fields_by_idx[f"VEG{vegyr}PC"][hit],
        }
        for c in ALL_FIELDS:
            if c == "STATE":
                continue   # collides with point's "state" (SQLite case-insensitive)
            rec[c] = fields_by_idx[c][hit]
        recs.append(rec)
    res = pd.DataFrame(recs)
    log(f"matched: contains={methods['contains']} nearest={methods['nearest']} unmatched={methods['unmatched']}")

    os.makedirs(os.path.join(OUT, "matched"), exist_ok=True)
    res.to_parquet(os.path.join(OUT, "matched", "usgs_points_wui_matched.parquet"), index=False)
    res_gdf = gpd.GeoDataFrame(res, geometry=gpd.points_from_xy(res.lon, res.lat), crs="EPSG:4326")
    res_gdf.to_file(os.path.join(OUT, "matched", "usgs_points_wui_matched.gpkg"),
                    layer="points", driver="GPKG")

    # spot-check is done externally by scripts/verify_pipeline_outputs.py (valid-block aware)

    stats = {
        "n_perimeters": 254,
        "n_wui_blocks": len(subset_gdf),
        "n_points": len(pts),
        "match_method": methods,
        "match_rate_contains": round(methods["contains"] / len(pts), 4),
        "WUI_CLASS_dist": res["WUI_CLASS"].value_counts(dropna=False).to_dict(),
        "WUI_decade_dist": res["WUI_decade"].value_counts().to_dict(),
        "points_per_state": res["state"].value_counts().to_dict(),
        "n_unmatched": len(unmatched),
    }
    with open(os.path.join(OUT, "matched", "wui_match_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, default=str)
    if unmatched:
        pd.DataFrame(unmatched, columns=["Fire_ID", "lon", "lat"]).to_csv(
            os.path.join(OUT, "matched", "unmatched_points.csv"), index=False)
    log("MATCH STATS:\n" + json.dumps(stats, indent=2, default=str))
    return stats

if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    SUBSET_GPKG = os.path.join(OUT, "wui", "wui_blocks_2012_2022_subset.gpkg")
    if os.path.exists(SUBSET_GPKG) and "--re-extract" not in sys.argv:
        log("resume: WUI subset already exists, loading from gpkg ...")
        subset = gpd.read_file(SUBSET_GPKG)
        log(f"loaded {len(subset)} blocks")
    else:
        tasks = step_perimeters()
        blk20_to_rec, fire_to_blocks = step_extract(tasks)
        subset = step_save_subset(blk20_to_rec, fire_to_blocks)
    step_match(subset)
    log("PIPELINE COMPLETE ->", OUT)
