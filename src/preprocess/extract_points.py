"""USGS 建筑点提取：audit geojson (EPSG:3857) -> 标准 DataFrame。"""
import geopandas as gpd
import pandas as pd


def extract_points(geojson_path: str, fire_id: str | None = None) -> pd.DataFrame:
    gdf = gpd.read_file(geojson_path)  # 已是 EPSG:3857，与栅格一致
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:3857")
    if fire_id is not None:
        gdf = gdf[gdf["Fire_ID"] == fire_id].copy()
    df = pd.DataFrame({
        "usgs_id": gdf["usgs_id"],
        "fire_id": gdf["Fire_ID"],
        "x": gdf.geometry.x,
        "y": gdf.geometry.y,
        "label": (gdf["bldg_cond"] == "B").astype(int),  # B=1 damaged, U=0 intact
    })
    return df.reset_index(drop=True)


def main():
    import os

    import yaml
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    df = extract_points(cfg["paths"]["usgs_points_geojson"], fire_id=None)
    df = df[df["fire_id"] == "CA_2018_CAMP"].reset_index(drop=True)
    out = f"{cfg['paths']['out_dir']}/points.parquet"
    os.makedirs(cfg["paths"]["out_dir"], exist_ok=True)
    df.to_parquet(out)
    print(f"saved {len(df)} points -> {out}")
    print(df.label.value_counts().to_string())


if __name__ == "__main__":
    main()
