# tests/test_export_naip_to_drive.py
"""export_naip_to_drive 纯函数测试：网格加载/日期断言/导出参数/清单组装/状态过滤。"""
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


class TestAssertGridMatchesPerimeter:
    def test_real_camp_gpkg_passes(self):
        """真实 CAMP 边界重算 bbox 与既知网格一致（回归锚点）。"""
        from scripts.export_naip_to_drive import (
            GRID_BBOX_CAMP_3857, assert_grid_matches_perimeter, load_cells_doc,
        )
        doc = load_cells_doc(_mini_doc())
        # 用真实 CAMP 网格参数替换合成 bbox（rows=9, cols=10）
        doc["grid"]["bbox_3857"] = list(GRID_BBOX_CAMP_3857)
        doc["grid"]["rows"], doc["grid"]["cols"] = 9, 10
        assert_grid_matches_perimeter(
            doc, Path("data/raw/mtbs_boundaries.gpkg"), buffer_m=500.0)

    def test_drifted_bbox_raises(self):
        from scripts.export_naip_to_drive import (
            GRID_BBOX_CAMP_3857, assert_grid_matches_perimeter, load_cells_doc,
        )
        doc = load_cells_doc(_mini_doc())
        drifted = list(GRID_BBOX_CAMP_3857); drifted[0] += 5.0
        doc["grid"]["bbox_3857"] = drifted
        doc["grid"]["rows"], doc["grid"]["cols"] = 9, 10
        with pytest.raises(AssertionError, match="漂移"):
            assert_grid_matches_perimeter(
                doc, Path("data/raw/mtbs_boundaries.gpkg"), buffer_m=500.0)
