"""全火场（CAMP N×M 子格）下载器与构建器测试。

覆盖三个关键不变量：
1. 跨格全局偏移后 500m 块 id 零混叠（fake 2x2 网格，偏移函数 + 真实切片集成两层层验证）；
2. --dry-run 只写 cells.json 清单、零网络请求；
3. cells.json 迭代器 / 断点续传状态机的单元级验证。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
import requests
from affine import Affine
from shapely.geometry import box

# ---- 微型栅格夹具参数：gsd=10m，cell=640m -> cell_px=64 ----
T_GSD = 10.0
T_CELL_M = 640.0
T_CELL_PX = 64
T_TILE = 32
T_STRIDE = 16


def _write_tif(path, bounds, width, height, gsd=T_GSD, fill=(1, 2, 3, 4)):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff", "width": width, "height": height, "count": 4,
        "dtype": "uint8", "crs": "EPSG:3857",
        "transform": Affine(gsd, 0.0, bounds[0], 0.0, -gsd, bounds[3]),
    }
    data = np.zeros((4, height, width), dtype=np.uint8)
    for band, value in enumerate(fill):
        data[band, ...] = value
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path


def _fake_cells_doc(tmp_path):
    """2x2 全满格 cells.json + 双期微型 tif（各 64x64 px，4 波段）。"""
    doc = {
        "schema_version": 1,
        "fire_name": "CAMP",
        "grid": {"bbox_3857": [0.0, 0.0, 2 * T_CELL_M, 2 * T_CELL_M],
                 "cell_size_m": T_CELL_M, "gsd": T_GSD, "rows": 2, "cols": 2,
                 "cell_px": T_CELL_PX},
        "cells": [],
    }
    for r in range(2):
        for c in range(2):
            bounds = (c * T_CELL_M, r * T_CELL_M, (c + 1) * T_CELL_M, (r + 1) * T_CELL_M)
            cell_dir = tmp_path / f"{r:02d}_{c:02d}"
            cell_dir.mkdir(exist_ok=True)
            _write_tif(cell_dir / "before.tif", bounds, T_CELL_PX, T_CELL_PX, fill=(1, 2, 3, 4))
            _write_tif(cell_dir / "after.tif", bounds, T_CELL_PX, T_CELL_PX, fill=(9, 8, 7, 6))
            doc["cells"].append({
                "id": f"{r:02d}_{c:02d}", "r": r, "c": c,
                "bounds_3857": list(bounds), "width_px": T_CELL_PX, "height_px": T_CELL_PX,
                "status": "done",
            })
    (tmp_path / "cells.json").write_text(json.dumps(doc), encoding="utf-8")
    return doc


# ---------------------------------------------------------------- 偏移与块混叠


def test_cell_pixel_offset_unit():
    from src.preprocess.build_full_fire import cell_pixel_offset
    assert cell_pixel_offset(0, 0, 1000) == (0, 0)
    assert cell_pixel_offset(1, 0, 1000) == (1000, 0)
    assert cell_pixel_offset(0, 1, 1000) == (0, 1000)
    assert cell_pixel_offset(3, 5, 8335) == (3 * 8335, 5 * 8335)


def test_global_centers_no_block_alias_fake_grid():
    """fake 2x2 网格：任意 500m 块 id 只能属于一个格（跨格零混叠）。"""
    from src.preprocess.align_and_tile import build_tile_origins
    from src.preprocess.build_full_fire import global_center
    cell_px, block_px = 1000, 500.0
    block_owners = {}
    for r in range(2):
        for c in range(2):
            for row0, col0 in build_tile_origins(cell_px, cell_px, 512, 384):
                g_cx, g_cy = global_center(col0 + 256, row0 + 256, r, c, cell_px)
                if (r, c, row0, col0) == (1, 1, 0, 0):
                    assert (g_cx, g_cy) == (1000 + 256, 1000 + 256)
                key = (int(g_cx // block_px), int(g_cy // block_px))
                block_owners.setdefault(key, set()).add((r, c))
    assert block_owners, "网格非空"
    assert all(len(v) == 1 for v in block_owners.values()), "不同格的 tile 不得共享同一块 id"


def test_process_cell_prefix_and_no_block_alias(tmp_path):
    """集成：真实切片函数跑 2x2 微型格，tile_id 前缀正确且跨格块 id 零混叠。"""
    from src.preprocess.build_full_fire import iter_cells, process_cell
    _fake_cells_doc(tmp_path)
    cells = iter_cells(tmp_path / "cells.json")
    assert [c["id"] for c in cells] == ["00_00", "00_01", "01_00", "01_01"]

    cfg = {"paths": {"out_dir": str(tmp_path / "out")},
           "tiling": {"tile_size": T_TILE, "stride": T_STRIDE}}
    perim = box(-1e6, -1e6, 1e6, 1e6)  # 覆盖一切（已 buffer 的边界）
    pts = pd.DataFrame({
        "usgs_id": ["p0", "p1"], "fire_id": ["CAMP"] * 2,
        "x": [100.0, 100.0 + T_CELL_M], "y": [100.0, 100.0 + T_CELL_M],
        "label": [1, 0],
    })
    all_rows = []
    for cell in cells:
        rows, _bs, _bss, _npix = process_cell(cell, cfg, perim, pts, cell_px=T_CELL_PX, gsd=T_GSD)
        all_rows.extend(rows)
    idx = pd.DataFrame(all_rows)
    assert idx.tile_id.is_unique
    assert set(idx.tile_id.str[:6]) == {"c00_00", "c00_01", "c01_00", "c01_01"}
    assert (tmp_path / "out" / "tiles" / "c00_00_r00000_c00000.npz").exists()
    assert (tmp_path / "out" / "annotations" / "c00_00_r00000_c00000.json").exists()

    # 跨格块 id 零混叠（block_px=40m 等效 500m 块规则的缩小版）
    block_px = 40.0
    owners = {}
    for row in idx.itertuples():
        key = (int(row.cx // block_px), int(row.cy // block_px))
        owners.setdefault(key, set()).add(row.tile_id[:6])
    assert all(len(v) == 1 for v in owners.values()), "不同格的 tile 不得共享同一块 id"

    # 点只落入其所在格：p0 -> 00_00，p1 -> 01_01
    per_cell = idx.groupby(idx.tile_id.str[:6]).n_points.sum()
    assert per_cell["c00_00"] == 1 and per_cell["c01_01"] == 1
    assert per_cell["c00_01"] == 0 and per_cell["c01_00"] == 0


def test_iter_cells_scan_fallback(tmp_path):
    """cells.json 丢失时扫目录迭代（保留双期 tif 的格），并跳过 pending 格。"""
    from src.preprocess.build_full_fire import iter_cells
    _fake_cells_doc(tmp_path)
    doc = json.loads((tmp_path / "cells.json").read_text(encoding="utf-8"))
    doc["cells"][2]["status"] = "pending"  # 01_00 待下载 -> 必须被跳过
    (tmp_path / "cells.json").write_text(json.dumps(doc), encoding="utf-8")
    cells = iter_cells(tmp_path / "cells.json")
    assert [c["id"] for c in cells] == ["00_00", "00_01", "01_01"]

    (tmp_path / "cells.json").unlink()  # 扫目录回退
    cells = iter_cells(tmp_path / "cells.json")
    assert [c["id"] for c in cells] == ["00_00", "00_01", "01_00", "01_01"]
    (tmp_path / "01_00" / "after.tif").unlink()
    cells = iter_cells(tmp_path / "cells.json")
    assert [c["id"] for c in cells] == ["00_00", "00_01", "01_01"]


# ---------------------------------------------------------------- 下载器 dry-run / 断点续传


def test_dry_run_writes_manifest_without_network(tmp_path, monkeypatch, capsys):
    def _no_net(self, *args, **kwargs):
        raise AssertionError("dry-run must not touch the network")

    monkeypatch.setattr(requests.Session, "get", _no_net)
    monkeypatch.setattr(requests.Session, "post", _no_net)
    monkeypatch.setattr(requests.Session, "request", _no_net)

    from scripts.download_full_fire_naip import main as download_main
    rc = download_main([
        "--bbox-csv", "0,0,11000,6000",
        "--cell-size", "5000",
        "--out-dir", str(tmp_path),
        "--dry-run",
    ])
    assert rc == 0
    doc = json.loads((tmp_path / "cells.json").read_text(encoding="utf-8"))
    grid = doc["grid"]
    assert (grid["rows"], grid["cols"]) == (2, 3)  # 6km -> 2 行，11km -> 3 列
    assert len(doc["cells"]) == 6
    assert all(c["status"] == "pending" for c in doc["cells"])
    assert not any((tmp_path).glob("*_*/before.tif")), "dry-run 不得写栅格"
    assert '"cells_total": 6' in capsys.readouterr().out

    # 边缘格裁剪到 bbox：末列/末行像素数小于满格
    by_rc = {(c["r"], c["c"]): c for c in doc["cells"]}
    assert by_rc[(0, 2)]["width_px"] < by_rc[(0, 0)]["width_px"]
    assert by_rc[(1, 0)]["height_px"] < by_rc[(0, 0)]["height_px"]
    assert by_rc[(0, 0)]["bounds_3857"] == [0.0, 1000.0, 5000.0, 6000.0]  # r0 在最北


def test_resume_skips_valid_done_cells(tmp_path):
    from scripts.download_full_fire_naip import main as download_main, pending_cells
    rc = download_main([
        "--bbox-csv", "0,0,400,300", "--cell-size", "200", "--gsd", "10",
        "--out-dir", str(tmp_path), "--dry-run",
    ])
    assert rc == 0
    doc = json.loads((tmp_path / "cells.json").read_text(encoding="utf-8"))
    assert len(doc["cells"]) == 4  # 2x2

    cell0 = doc["cells"][0]
    assert (cell0["r"], cell0["c"]) == (0, 0)
    _write_tif(tmp_path / "00_00" / "before.tif", cell0["bounds_3857"], 20, 20, gsd=10)
    _write_tif(tmp_path / "00_00" / "after.tif", cell0["bounds_3857"], 20, 20, gsd=10)
    doc["cells"][0]["status"] = "done"
    (tmp_path / "cells.json").write_text(json.dumps(doc), encoding="utf-8")

    pending = pending_cells(doc, tmp_path)
    assert [c["id"] for c in pending] == ["00_01", "01_00", "01_01"]

    # 状态与磁盘不符（文件被删）时必须回到 pending（重新校验）
    (tmp_path / "00_00" / "after.tif").unlink()
    pending = pending_cells(doc, tmp_path)
    assert "00_00" in [c["id"] for c in pending]


def test_plan_cells_preserves_status_on_match_and_rejects_mismatch(tmp_path):
    from scripts.download_full_fire_naip import plan_cells
    bbox = (0.0, 0.0, 400.0, 300.0)
    doc = plan_cells(tmp_path, bbox, cell_size_m=200.0, gsd=10.0)
    doc["cells"][0]["status"] = "done"
    (tmp_path / "cells.json").write_text(json.dumps(doc), encoding="utf-8")
    # 同参数重规划：保留状态
    doc2 = plan_cells(tmp_path, bbox, cell_size_m=200.0, gsd=10.0)
    assert doc2["cells"][0]["status"] == "done"
    # 网格参数不一致：拒绝静默覆盖
    import pytest
    with pytest.raises(RuntimeError):
        plan_cells(tmp_path, bbox, cell_size_m=100.0, gsd=10.0)


def test_parse_cells_spec():
    import pytest

    from scripts.download_full_fire_naip import parse_cells_spec
    assert parse_cells_spec("r0:r3,c0:c5", rows=9, cols=10) == (0, 3, 0, 5)
    assert parse_cells_spec("r2:r2,c4:c4", rows=9, cols=10) == (2, 2, 4, 4)
    for bad in ["r0:r3", "c0:c5,r0:r3", "r3:r0,c0:c5", "r0:r9,c0:c5",
                "r0:r3,c0:c11", "x0:r3,c0:c5", "r-1:r3,c0:c5"]:
        with pytest.raises(ValueError):
            parse_cells_spec(bad, rows=9, cols=10)


def test_subtile_splits_respect_cap():
    from scripts.download_full_fire_naip import subtile_splits
    # 8335 px / 1667 上限 -> 5 块，每块 <= 1667 且无缝覆盖
    splits = subtile_splits(8335, 1667)
    assert len(splits) == 5
    assert all(b - a <= 1667 for a, b in splits)
    assert splits[0][0] == 0 and splits[-1][1] == 8335
    assert all(b == c for (_, b), (c, _) in zip(splits, splits[1:]))
    # 小于上限时单块
    assert subtile_splits(100, 1667) == [(0, 100)]
    # 不整除时块大小相差 <=1
    splits = subtile_splits(1000, 300)
    sizes = [b - a for a, b in splits]
    assert max(sizes) - min(sizes) <= 1


# ---------------------------------------------------------------- main() 端到端（真实 gpkg + 临时 config）


def _textured_tif(path, bounds, width, height, gsd=T_GSD):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff", "width": width, "height": height, "count": 4,
        "dtype": "uint8", "crs": "EPSG:3857",
        "transform": Affine(gsd, 0.0, bounds[0], 0.0, -gsd, bounds[3]),
    }
    yy, xx = np.mgrid[0:height, 0:width]
    data = np.stack([(xx * 3 + yy * 5 + b * 17) % 251 for b in range(4)]).astype("uint8")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path


def test_build_full_fire_main_end_to_end(tmp_path):
    """main() 全链路：cells.json -> 点提取 -> 切片 -> 全局 tile_index -> 块划分。

    用真实 CAMP gpkg/USGS 点 + 北 5km ROI 中心的一个微型 2x2 格（1280m 见方），
    验证 yaml 键接线、全局坐标汇总与 block_splits_full.json 落盘。
    """
    import yaml

    from src.preprocess.build_full_fire import main as build_main

    repo = Path(__file__).resolve().parents[1]
    gpkg = repo / "data" / "raw" / "mtbs_boundaries.gpkg"
    usgs = repo / "data" / "raw" / "usgs_inside_mtbs.gpkg"
    if not (gpkg.exists() and usgs.exists()):
        pytest.skip("repo data/raw 火边界或 USGS 点缺失")

    raw = tmp_path / "naip_full"
    raw.mkdir()
    ox, oy = -13536500.0, 4837500.0  # 北 5km ROI 中心区域（火边界内、点密集）
    cells = []
    for r in range(2):
        for c in range(2):
            bounds = (ox + c * T_CELL_M, oy + r * T_CELL_M,
                      ox + (c + 1) * T_CELL_M, oy + (r + 1) * T_CELL_M)
            cdir = raw / f"{r:02d}_{c:02d}"
            cdir.mkdir()
            _textured_tif(cdir / "before.tif", bounds, T_CELL_PX, T_CELL_PX)
            _textured_tif(cdir / "after.tif", bounds, T_CELL_PX, T_CELL_PX)
            cells.append({"id": f"{r:02d}_{c:02d}", "r": r, "c": c,
                          "bounds_3857": list(bounds), "width_px": T_CELL_PX,
                          "height_px": T_CELL_PX, "status": "done",
                          "error": None, "before": None, "after": None})
    bbox = [ox, oy, ox + 2 * T_CELL_M, oy + 2 * T_CELL_M]
    doc = {"schema_version": 1, "fire_name": "CAMP",
           "grid": {"bbox_3857": bbox, "cell_size_m": T_CELL_M, "gsd": T_GSD,
                    "cell_px": T_CELL_PX, "rows": 2, "cols": 2},
           "cells": cells}
    (raw / "cells.json").write_text(json.dumps(doc), encoding="utf-8")

    cfg = {
        "project": "test_full_fire",
        "paths": {"usgs_points_gpkg": str(usgs), "fire_perimeter_gpkg": str(gpkg),
                  "fire_name": "CAMP", "out_dir": str(tmp_path / "out"),
                  "splits_dir": str(tmp_path / "splits")},
        "tiling": {"tile_size": T_TILE, "stride": T_STRIDE, "perimeter_buffer_m": 200},
        "split": {"block_size_m": 40, "ratios": {"train": 0.7, "val": 0.15, "test": 0.15},
                  "seed": 42},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    build_main(config=str(cfg_path), cells_json=str(raw / "cells.json"))

    idx = pd.read_csv(tmp_path / "out" / "tile_index.csv")
    assert len(idx) > 0 and idx.tile_id.is_unique
    assert set(idx.tile_id.str[:6]) == {"c00_00", "c00_01", "c01_00", "c01_01"}
    assert set(idx.split) <= {"train", "val", "test"}
    points = pd.read_parquet(tmp_path / "out" / "points.parquet")
    assert points.x.between(bbox[0], bbox[2]).all() and points.y.between(bbox[1], bbox[3]).all()
    # 网格无缝且互不重叠 -> 每个点恰好落在其所在格的一个 tile 里（步进重叠除外）
    assert 0 < idx.n_points.sum() <= len(points) * 4
    stats = json.loads((tmp_path / "out" / "stats.json").read_text(encoding="utf-8"))
    assert stats["n_tiles"] == len(idx) and stats["n_cells"] == 4
    splits_doc = json.loads((tmp_path / "splits" / "block_splits_full.json").read_text(encoding="utf-8"))
    listed = [t for part in splits_doc["splits"].values() for t in part]
    assert sorted(listed) == sorted(idx.tile_id.tolist())
    # 全局 cx/cy 跨格无重叠（块 id 不混叠的等价刻画，block_px = 40m/10mps = 4px）
    block_px = 40.0 / T_GSD
    owners = {}
    for row in idx.itertuples():
        key = (int(row.cx // block_px), int(row.cy // block_px))
        owners.setdefault(key, set()).add(row.tile_id[:6])
    assert all(len(v) == 1 for v in owners.values())
