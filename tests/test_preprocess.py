import numpy as np
import pytest

ROI_BOUNDS = (-13539000.0, 4835000.0, -13534000.0, 4840000.0)
GSD = 0.5998800239952009


def test_extract_points_counts(tmp_path):
    from src.preprocess.extract_points import extract_points
    cfg_points = ("K:/code/global_wildfire/camp_before_after_5km/"
                  "usgs_missed_binary_pairs/usgs_model_property_match_audit.geojson")
    df = extract_points(cfg_points, fire_id="CA_2018_CAMP")
    assert len(df) == 3003
    assert (df.label == 1).sum() == 2558   # bldg_cond == B
    assert (df.label == 0).sum() == 445    # bldg_cond == U
    # 所有点落在 5km 栅格范围内
    assert df.x.between(ROI_BOUNDS[0], ROI_BOUNDS[2]).all()
    assert df.y.between(ROI_BOUNDS[1], ROI_BOUNDS[3]).all()
