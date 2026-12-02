from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROI_BOUNDS = (-13539000.0, 4835000.0, -13534000.0, 4840000.0)
GSD = 0.5998800239952009
REPO = Path(__file__).resolve().parents[1]
AUDIT_GEOJSON = REPO / "data" / "raw" / "usgs_model_property_match_audit.geojson"
USGS_GPKG = REPO / "data" / "raw" / "usgs_inside_mtbs.gpkg"


def test_extract_points_counts(tmp_path):
    from src.preprocess.extract_points import extract_points
    if not AUDIT_GEOJSON.exists():
        pytest.skip("audit geojson 不在仓库 data/raw 下")
    df = extract_points(str(AUDIT_GEOJSON), fire_id="CA_2018_CAMP")
    assert len(df) == 3003
    assert (df.label == 1).sum() == 2558   # bldg_cond == B
    assert (df.label == 0).sum() == 445    # bldg_cond == U
    # 所有点落在 5km 栅格范围内
    assert df.x.between(ROI_BOUNDS[0], ROI_BOUNDS[2]).all()
    assert df.y.between(ROI_BOUNDS[1], ROI_BOUNDS[3]).all()


def test_tile_grid_covers_all_points():
    from src.preprocess.align_and_tile import build_tile_origins
    W = H = 8335; size = 512; stride = 384
    origins = build_tile_origins(W, H, size, stride)
    assert origins[0] == (0, 0)
    assert origins[-1][0] == H - size and origins[-1][1] == W - size
    assert all(0 <= r <= H - size and 0 <= c <= W - size for r, c in origins)
    # 步进覆盖：相邻起点间距 <= stride（末块贴边例外）
    rs = sorted({r for r, _ in origins})
    assert all(b - a <= stride for a, b in zip(rs, rs[1:]))


def test_point_roundtrip_in_tile():
    from src.preprocess.align_and_tile import world_to_pixel, tile_local_coords, pixel_to_world
    # 真实点（audit geojson 首要素）
    col, row = world_to_pixel(-13534084.238001686, 4835142.6526039895, ROI_BOUNDS, GSD)
    row0, col0 = 4576, 8192
    lx, ly = tile_local_coords(col, row, row0, col0)
    wx, wy = pixel_to_world(col0 + lx, row0 + ly, ROI_BOUNDS, GSD)
    assert abs(wx - (-13534084.238001686)) < GSD
    assert abs(wy - 4835142.6526039895) < GSD


def test_block_split_no_leakage_and_deterministic(tmp_path):
    from src.preprocess.split_by_block import assign_splits
    idx = pd.DataFrame({"cx": np.random.uniform(0, 5000, 300), "cy": np.random.uniform(0, 5000, 300)})
    s1 = assign_splits(idx, block_m=500, ratios=(0.7, 0.15, 0.15), seed=42)
    s2 = assign_splits(idx, block_m=500, ratios=(0.7, 0.15, 0.15), seed=42)
    assert (s1 == s2).all(), "划分必须确定可复现"
    blocks = pd.DataFrame({"bx": (idx.cx // 500).astype(int), "cy": (idx.cy // 500).astype(int), "s": s1})
    assert blocks.groupby(["bx", "cy"])["s"].nunique().max() == 1
    for part in ["train", "val", "test"]:
        assert (s1 == part).mean() > 0.05, "三份都不能为空"


def test_combined_global_cy_no_block_alias():
    # 北区 tile (row0=100) 与南区 tile (row0=100) 的全局 cy 必须差 8335
    # （从而 500m 块 id 不同，杜绝跨区泄漏）——直接测 build_combined 的辅助函数
    from src.preprocess.build_combined import global_cy
    assert global_cy("n", 100 + 256) == 100 + 256
    assert global_cy("s", 100 + 256) == 100 + 256 + 8335


def test_combined_points_within_bounds(tmp_path):
    from src.preprocess.build_combined import extract_camp_points
    if not USGS_GPKG.exists():
        pytest.skip("usgs gpkg 不在仓库 data/raw 下")
    df = extract_camp_points(str(USGS_GPKG))
    assert 9000 <= len(df) <= 9150
    assert df.x.between(-13539000, -13534000).all() and df.y.between(4830000, 4840000).all()
    assert ((df.label == 1).sum(), (df.label == 0).sum()) == (7837, 1234)
