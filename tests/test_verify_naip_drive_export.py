# tests/test_verify_naip_drive_export.py
"""verify 脚本纯函数测试：合成 tif 夹具 + 坐标/波段/邻接/NIR 启发式检查。"""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

GSD = 0.5998800239952009


def _write_tif(path, bounds, width=64, height=64, crs="EPSG:3857", count=4,
               dtype="uint8", fill=(100, 120, 80, 200), gsd=GSD):
    """合成校验夹具 tif；fill=(R,G,B,N)，N>R 模拟植被。"""
    xmin, ymin, xmax, ymax = bounds
    transform = from_origin(xmin, ymax, gsd, gsd)
    data = np.zeros((count, height, width), dtype=dtype)
    for b in range(count):
        data[b, :, :] = fill[b % len(fill)]
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height,
                       count=count, dtype=dtype, crs=crs, transform=transform) as ds:
        ds.write(data)
    return Path(path)


def _exp(bounds, width=64, height=64):
    return {"crs": "EPSG:3857", "bands": ["R", "G", "B", "N"], "dtype": "uint8",
            "gsd": GSD, "bounds_3857": list(bounds), "width_px": width, "height_px": height}


class TestCheckRaster:
    def test_perfect_pass(self, tmp_path):
        from scripts.verify_naip_drive_export import check_raster
        p = _write_tif(tmp_path / "ok.tif", [0, 0, 64 * GSD, 64 * GSD])
        issues = check_raster(p, _exp([0, 0, 64 * GSD, 64 * GSD]))
        assert issues == []

    def test_wrong_crs(self, tmp_path):
        from scripts.verify_naip_drive_export import check_raster
        p = _write_tif(tmp_path / "crs.tif", [0, 0, 64 * GSD, 64 * GSD], crs="EPSG:4326")
        issues = check_raster(p, _exp([0, 0, 64 * GSD, 64 * GSD]))
        assert any(i["check"] == "crs" and i["status"] == "FAIL" for i in issues)

    def test_wrong_band_count(self, tmp_path):
        from scripts.verify_naip_drive_export import check_raster
        p = _write_tif(tmp_path / "cnt.tif", [0, 0, 64 * GSD, 64 * GSD], count=3)
        issues = check_raster(p, _exp([0, 0, 64 * GSD, 64 * GSD]))
        assert any(i["check"] == "band_count" and i["status"] == "FAIL" for i in issues)

    def test_wrong_dtype(self, tmp_path):
        from scripts.verify_naip_drive_export import check_raster
        p = _write_tif(tmp_path / "dt.tif", [0, 0, 64 * GSD, 64 * GSD], dtype="uint16")
        issues = check_raster(p, _exp([0, 0, 64 * GSD, 64 * GSD]))
        assert any(i["check"] == "dtype" and i["status"] == "FAIL" for i in issues)

    def test_shifted_origin(self, tmp_path):
        from scripts.verify_naip_drive_export import check_raster
        p = _write_tif(tmp_path / "sh.tif", [10, 0, 10 + 64 * GSD, 64 * GSD])
        issues = check_raster(p, _exp([0, 0, 64 * GSD, 64 * GSD]))
        assert any(i["check"] == "origin" and i["status"] == "FAIL" for i in issues)

    def test_edge_rounding_bounds_pass(self, tmp_path):
        """边缘格名义右/下界与像素网格差 <半像元（round 取整）应 PASS。"""
        from scripts.verify_naip_drive_export import check_raster
        nominal = [0.0, 0.0, 64 * GSD + 0.11, 64 * GSD + 0.11]
        p = _write_tif(tmp_path / "edge.tif", nominal)  # 实际右/下=64*GSD，差0.11m<0.3m
        assert check_raster(p, _exp(nominal)) == []

    def test_beyond_half_pixel_fails(self, tmp_path):
        from scripts.verify_naip_drive_export import check_raster
        nominal = [0.0, 0.0, 64 * GSD + 0.5, 64 * GSD + 0.5]  # 差 0.5m > 半像元
        p = _write_tif(tmp_path / "off.tif", nominal)
        issues = check_raster(p, _exp(nominal))
        assert any(i["check"] == "bounds" and i["status"] == "FAIL" for i in issues)


class TestAdjacency:
    def test_seamless_pass_and_gap_fail(self):
        from scripts.verify_naip_drive_export import check_adjacency
        a = _exp([0, 0, 5000, 5000]); b = _exp([5000, 0, 10000, 5000])
        assert check_adjacency([a, b], phase_key=lambda e: "same") == []
        c = _exp([5001.0, 0, 10001.0, 5000])  # 1m 缝隙
        assert any(i["status"] == "FAIL" for i in check_adjacency([a, c],
                   phase_key=lambda e: "same"))

    def test_different_phases_not_compared(self):
        from scripts.verify_naip_drive_export import check_adjacency
        a = _exp([0, 0, 5000, 5000]); b = _exp([5001.0, 0, 10001.0, 5000])
        assert check_adjacency([a, b], phase_key=lambda e: e is b and "x" or "y") == []


class TestNirHeuristic:
    def test_vegetation_no_warn(self, tmp_path):
        from scripts.verify_naip_drive_export import nir_heuristic
        p = _write_tif(tmp_path / "veg.tif", [0, 0, 64 * GSD, 64 * GSD])  # N=200 > R=100
        assert nir_heuristic(p) is None

    def test_urban_warn(self, tmp_path):
        from scripts.verify_naip_drive_export import nir_heuristic
        p = _write_tif(tmp_path / "urb.tif", [0, 0, 64 * GSD, 64 * GSD],
                       fill=(200, 120, 80, 60))  # N=60 < R=200
        assert nir_heuristic(p) is not None and "WARN" in nir_heuristic(p)


class TestDateCrossCheck:
    def test_manifest_dates_ordered(self):
        from scripts.verify_naip_drive_export import date_cross_check
        entry = {"drive_file": "camp_r01_c01_before_2018.tif",
                 "phase": "before_2018", "fire_date": "2018-11-08",
                 "provenance": {"acquisition_dates": ["2018-07-17", "2018-07-21"]}}
        assert date_cross_check(entry) is None
        bad = {"drive_file": "camp_r01_c01_before_2018.tif",
               "phase": "before_2018", "fire_date": "2018-11-08",
               "provenance": {"acquisition_dates": ["2020-07-09"]}}
        assert date_cross_check(bad) is not None

    def test_filename_year_match(self):
        from scripts.verify_naip_drive_export import date_cross_check
        entry = {"drive_file": "camp_r04_c04_before_2018.tif", "phase": "before_2018",
                 "fire_date": "2018-11-08",
                 "provenance": {"acquisition_dates": ["2018-07-17"]}}
        assert date_cross_check(entry) is None
        entry["drive_file"] = "camp_r04_c04_before_2019.tif"  # 文件名年份与 phase 不符
        assert date_cross_check(entry) is not None
