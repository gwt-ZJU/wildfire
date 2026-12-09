# scripts/sampling/tile_sampler.py
"""按配额表从瓦片清单抽样。真实运行待 NAIP 瓦片清单（align_and_tile 阶段）。

清单 CSV schema: tile_id, fire_id, n_B, n_U, wui_group, density_band, eco_l2, grid_id, geometry_wkt
输出: GPKG（瓦片多边形 + 属性, EPSG:4326）+ CSV 属性表。
"""
import sys, os
import numpy as np
import pandas as pd

def sample_tiles(inventory, quota_table, seed=1):
    """B 格取含 B 点的瓦片，U 格取仅 U 点瓦片；同 (fire_id, grid_id) 至多 1 瓦片。

    inventory 可为 DataFrame（带 geometry 列）或纯属性表（无 geometry）。
    返回带 bldg_cond 列的抽样结果。
    """
    rng = np.random.default_rng(seed)
    inv = inventory.copy()
    used = set()
    sel = []
    for _, row in quota_table.iterrows():
        if row.quota <= 0:
            continue
        g, band, cond = row.cell.split("|")
        band = int(band)
        cand = inv[(inv.wui_group == g) & (inv.density_band == band) &
                   (inv.eco_l2 == row.NA_L2NAME)]
        if cond == "B":
            cand = cand[cand.n_B >= 1]
        else:
            cand = cand[(cand.n_B == 0) & (cand.n_U >= 1)]
        take = 0
        for _, t in cand.sample(frac=1, random_state=int(rng.integers(0, 2**31))).iterrows():
            key = (t.fire_id, t.grid_id)
            if key in used:
                continue
            used.add(key)
            rec = dict(t)
            rec["bldg_cond"] = cond
            sel.append(rec)
            take += 1
            if take >= row.quota:
                break
    return pd.DataFrame(sel)

if __name__ == "__main__":
    import yaml
    if len(sys.argv) < 3:
        print("usage: python tile_sampler.py <inventory.csv> <out.gpkg>")
        sys.exit(1)
    cfg = yaml.safe_load(open(r"K:\code\global_wildfire\configs\sampling.yaml", encoding="utf-8"))
    inv = pd.read_csv(sys.argv[1])
    if "geometry_wkt" in inv.columns:
        import geopandas as gpd
        from shapely import wkt
        inv["geometry"] = inv["geometry_wkt"].map(wkt.loads)
    quota = pd.read_csv(os.path.join(cfg["paths"]["splits_dir"], "quota_table.csv"))
    sel = sample_tiles(inv, quota)
    out_base = os.path.splitext(sys.argv[2])[0]
    sel.to_csv(out_base + ".csv", index=False)
    if "geometry" in sel.columns:
        gdf = gpd.GeoDataFrame(sel, geometry="geometry", crs="EPSG:4326")
        gdf.to_file(sys.argv[2], layer="sampled_tiles", driver="GPKG")
    print("sampled tiles:", len(sel))
