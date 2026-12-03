# tests/test_export_naip_to_drive.py
"""export_naip_to_drive 纯函数测试：网格加载/日期断言/导出参数/清单组装/状态过滤。"""
from datetime import datetime, timezone
from pathlib import Path

import pytest


def _mini_doc(rows=2, cols=2, cell_m=5000.0, gsd=0.5998800239952009):
    """合成 2x2 cells.json（不依赖仓库运行时文件）。"""
    bbox = [0.0, 0.0, cols * cell_m, rows * cell_m]
    cells = []
    for r in range(rows):
        for c in range(cols):
            w = min(cell_m, bbox[2] - c * cell_m)
            h = min(cell_m, bbox[3] - (rows - 1 - r) * cell_m)
            cells.append({
                "id": f"{r:02d}_{c:02d}", "r": r, "c": c,
                "bounds_3857": [c * cell_m, r * cell_m, c * cell_m + w, r * cell_m + h],
                "width_px": round(w / gsd), "height_px": round(h / gsd),
            })
    return {"schema_version": 1, "fire_name": "CAMP", "fire_date": "2018-11-08",
            "grid": {"bbox_3857": bbox, "cell_size_m": cell_m, "gsd": gsd,
                     "cell_px": round(cell_m / gsd), "rows": rows, "cols": cols},
            "cells": cells}


class TestLoadCellsDoc:
    def test_valid_doc(self):
        from scripts.export_naip_to_drive import load_cells_doc
        doc = _mini_doc()
        assert load_cells_doc(doc) is doc  # 原样通过并返回

    def test_bad_schema_version(self):
        from scripts.export_naip_to_drive import load_cells_doc
        doc = _mini_doc(); doc["schema_version"] = 2
        with pytest.raises(ValueError, match="schema_version"):
            load_cells_doc(doc)

    def test_missing_cell_key(self):
        from scripts.export_naip_to_drive import load_cells_doc
        doc = _mini_doc(); del doc["cells"][0]["width_px"]
        with pytest.raises(ValueError, match="width_px"):
            load_cells_doc(doc)

    def test_cell_count_mismatch(self):
        from scripts.export_naip_to_drive import load_cells_doc
        doc = _mini_doc(); doc["cells"] = doc["cells"][:3]
        with pytest.raises(ValueError, match="cells 数量"):
            load_cells_doc(doc)

    def test_missing_grid_key(self):
        from scripts.export_naip_to_drive import load_cells_doc
        doc = _mini_doc(); del doc["grid"]["gsd"]
        with pytest.raises(ValueError, match="gsd"):
            load_cells_doc(doc)

    def test_gsd_mismatch_raises(self):
        from scripts.export_naip_to_drive import load_cells_doc
        doc = _mini_doc(); doc["grid"]["gsd"] = 1.0
        with pytest.raises(ValueError, match="gsd"):
            load_cells_doc(doc)

    def test_cell_size_mismatch_raises(self):
        from scripts.export_naip_to_drive import load_cells_doc
        doc = _mini_doc(); doc["grid"]["cell_size_m"] = 4000.0
        with pytest.raises(ValueError, match="cell_size_m"):
            load_cells_doc(doc)


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "data" / "raw" / "mtbs_boundaries.gpkg").exists(),
    reason="mtbs_boundaries.gpkg untracked (data/raw/ gitignored); local regression anchor",
)
class TestAssertGridMatchesPerimeter:
    def test_real_camp_gpkg_passes(self):
        """真实 CAMP 边界重算 bbox 与既知网格一致（回归锚点）。"""
        from scripts.export_naip_to_drive import (
            DEFAULT_GPKG, GRID_BBOX_CAMP_3857, assert_grid_matches_perimeter, load_cells_doc,
        )
        doc = load_cells_doc(_mini_doc())
        # 用真实 CAMP 网格参数替换合成 bbox（rows=9, cols=10）
        doc["grid"]["bbox_3857"] = list(GRID_BBOX_CAMP_3857)
        doc["grid"]["rows"], doc["grid"]["cols"] = 9, 10
        assert_grid_matches_perimeter(
            doc, DEFAULT_GPKG, buffer_m=500.0)

    def test_drifted_bbox_raises(self):
        from scripts.export_naip_to_drive import (
            DEFAULT_GPKG, GRID_BBOX_CAMP_3857, assert_grid_matches_perimeter, load_cells_doc,
        )
        doc = load_cells_doc(_mini_doc())
        drifted = list(GRID_BBOX_CAMP_3857); drifted[0] += 5.0
        doc["grid"]["bbox_3857"] = drifted
        doc["grid"]["rows"], doc["grid"]["cols"] = 9, 10
        with pytest.raises(AssertionError, match="漂移"):
            assert_grid_matches_perimeter(
                doc, DEFAULT_GPKG, buffer_m=500.0)


FIRE_EPOCH_MS = int(datetime(2018, 11, 8, tzinfo=timezone.utc).timestamp() * 1000)
D_20180717 = int(datetime(2018, 7, 17, tzinfo=timezone.utc).timestamp() * 1000)
D_20180721 = int(datetime(2018, 7, 21, tzinfo=timezone.utc).timestamp() * 1000)
D_20200709 = int(datetime(2020, 7, 9, tzinfo=timezone.utc).timestamp() * 1000)


class TestCheckDates:
    def test_before_ok(self):
        from scripts.export_naip_to_drive import check_dates
        scenes = [{"id": "a", "time_ms": D_20180717}, {"id": "b", "time_ms": D_20180721}]
        prov = check_dates(scenes, "before_2018", FIRE_EPOCH_MS)
        assert prov["timing_class"] == "pre_fire"
        assert prov["timing_basis"] == "system:time_start"
        assert prov["acquisition_dates"] == ["2018-07-17", "2018-07-21"]
        assert prov["source_scene_ids"] == ["a", "b"]

    def test_after_ok(self):
        from scripts.export_naip_to_drive import check_dates
        prov = check_dates([{"id": "x", "time_ms": D_20200709}], "after_2020", FIRE_EPOCH_MS)
        assert prov["timing_class"] == "post_fire"

    def test_before_with_postfire_scene_raises(self):
        from scripts.export_naip_to_drive import check_dates
        scenes = [{"id": "a", "time_ms": D_20180717}, {"id": "bad", "time_ms": D_20200709}]
        with pytest.raises(ValueError, match="时相违规"):
            check_dates(scenes, "before_2018", FIRE_EPOCH_MS)

    def test_after_with_prefire_scene_raises(self):
        from scripts.export_naip_to_drive import check_dates
        with pytest.raises(ValueError, match="时相违规"):
            check_dates([{"id": "bad", "time_ms": D_20180717}], "after_2020", FIRE_EPOCH_MS)

    def test_empty_scenes_raises(self):
        from scripts.export_naip_to_drive import check_dates
        with pytest.raises(ValueError, match="无 NAIP 覆盖"):
            check_dates([], "before_2018", FIRE_EPOCH_MS)

    def test_windows_bisect_fire_date(self):
        """时间窗常量必须以起火日为界（窗口端点 == FIRE_DATE）。"""
        from scripts.export_naip_to_drive import FIRE_DATE, PHASE_WINDOWS
        assert PHASE_WINDOWS["before_2018"][1] == FIRE_DATE
        assert PHASE_WINDOWS["after_2020"][0] == FIRE_DATE

    def test_fire_epoch_boundary(self):
        """起火日当天的景：before 相违规（>=），after 相合法。锁定边界语义。"""
        from scripts.export_naip_to_drive import check_dates
        with pytest.raises(ValueError, match="时相违规"):
            check_dates([{"id": "e", "time_ms": FIRE_EPOCH_MS}],
                        "before_2018", FIRE_EPOCH_MS)
        prov = check_dates([{"id": "e", "time_ms": FIRE_EPOCH_MS}],
                           "after_2020", FIRE_EPOCH_MS)
        assert prov["timing_class"] == "post_fire"


class TestBuildExportConfig:
    def test_exact_config(self):
        from scripts.export_naip_to_drive import GSD, build_export_config
        cell = {"r": 4, "c": 4, "bounds_3857": [100.0, 200.0, 100.0 + 5000, 200.0 + 5000],
                "width_px": 8335, "height_px": 8335}
        cfg = build_export_config(cell, "before_2018", gsd=GSD, folder="camp_full_fire_naip")
        assert cfg["description"] == "camp_r04_c04_before_2018"
        assert cfg["fileNamePrefix"] == "camp_r04_c04_before_2018"
        assert cfg["folder"] == "camp_full_fire_naip"
        assert cfg["crs"] == "EPSG:3857"
        assert cfg["crsTransform"] == [GSD, 0, 100.0, 0, -GSD, 200.0 + 5000]
        assert cfg["dimensions"] == "8335x8335"
        assert cfg["maxPixels"] == 10_000_000_000
        assert cfg["fileDimensions"] == 8448
        assert set(cfg) == {"description", "fileNamePrefix", "folder", "crs",
                             "crsTransform", "dimensions", "maxPixels", "fileDimensions"}

    def test_edge_cell_partial_dims(self):
        from scripts.export_naip_to_drive import build_export_config
        cell = {"r": 8, "c": 9, "bounds_3857": [0.0, 0.0, 3335.0, 4323.0],
                "width_px": 5560, "height_px": 7207}
        cfg = build_export_config(cell, "after_2020", gsd=0.6, folder="f")
        assert cfg["dimensions"] == "5560x7207"


class TestManifestEntry:
    def test_entry_structure(self):
        from scripts.export_naip_to_drive import manifest_entry
        cell = {"id": "04_04", "r": 4, "c": 4,
                "bounds_3857": [1.0, 2.0, 3.0, 4.0], "width_px": 8335, "height_px": 8335}
        prov = {"timing_class": "pre_fire", "timing_basis": "system:time_start",
                "source_scene_ids": ["s1"], "acquisition_dates": ["2018-07-17"]}
        entry = manifest_entry(cell, "before_2018", prov)
        assert entry["drive_file"] == "camp_r04_c04_before_2018.tif"
        assert entry["cell_id"] == "04_04"
        assert entry["phase"] == "before_2018"
        assert entry["expected"]["crs"] == "EPSG:3857"
        assert entry["expected"]["bands"] == ["R", "G", "B", "N"]
        assert entry["expected"]["dtype"] == "uint8"
        assert entry["expected"]["bounds_3857"] == [1.0, 2.0, 3.0, 4.0]
        assert entry["expected"]["width_px"] == 8335
        assert entry["provenance"] == prov
