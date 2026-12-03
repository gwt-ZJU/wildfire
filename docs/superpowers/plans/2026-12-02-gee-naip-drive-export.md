# GEE NAIP 全火场 Drive 导出 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 Camp Fire (2018) 全火场 90 格网格的灾前(2018)/灾后(2020) NAIP 通过 GEE `Export.image.toDrive` 导入 Drive 文件夹 `camp_full_fire_naip`（180 个 GeoTIFF），并提供下载后坐标/波段/日期校验脚本。

**Architecture:** 两个新脚本（`scripts/export_naip_to_drive.py` 导出+监控+重试、`scripts/verify_naip_drive_export.py` 校验）。纯函数（网格校验/日期断言/导出参数构造/清单组装）与 EE 网络薄层分离，前者全 TDD。网格复用 `cells.json` 唯一真源，提交前用火场边界重算断言；导出用 `dimensions + crsTransform` 锁定网格。

**Tech Stack:** Python 3.12, earthengine-api ≥1.7, rasterio, geopandas（复用 `scripts/download_full_fire_naip.py` 的 `compute_fire_bbox`/`parse_cells_spec`/`write_json_atomic`），pytest。

**工作目录：** 所有路径相对 `K:\code\global_wildfire\code`（git 仓库，当前分支 `feature/aug-reg-overfit-fix`）。测试命令一律 `cd K:\code\global_wildfire\code && python -m pytest ...`。

**关键既有事实（工程师需知）：**
- `data/raw/naip_full/cells.json`：`schema_version=1`；`grid` 含 `bbox_3857=[-13556745.842912376, 4807280.54941062, -13508410.38639051, 4851604.0359647665]`、`cell_size_m=5000.0`、`gsd=0.5998800239952009`、`cell_px=8335`、`rows=9`、`cols=10`；`cells[]` 每项含 `id`("04_04")、`r`、`c`、`bounds_3857[xmin,ymin,xmax,ymax]`、`width_px`、`height_px`（边缘格小于 8335）。该文件是运行时产物（未进 git），测试不得依赖它。
- `data/raw/mtbs_boundaries.gpkg`：layer `mtbs_boundaries`，`fire_name='CAMP'`，EPSG:4326。**注意：`data/raw/` 整体被 .gitignore 忽略，此文件未进 git**（仅存在于本机与部署包 tar 中）——依赖它的测试必须加 `skipif` 防护，Task 9 各步骤均以本机存在该文件为前提。
- `scripts/download_full_fire_naip.py` 可导入复用（测试惯例 `from scripts.download_full_fire_naip import ...`，见 `tests/test_full_fire.py:166`）。
- GEE 侧事实：NAIP 集合 `USDA/NAIP/DOQQ`，波段名 `R,G,B,N`（uint8）；该区域灾前实拍 2018-07-16~21、灾后 2020-07-08/09；EE 默认项目已 `set_project wildfire-516523`。
- GEE 任务的 Drive 导出无自定义 TIFF tag 能力 → 日期凭证写入本地 manifest。

---

### Task 1: 导出脚本骨架 + 网格清单加载校验

**Files:**
- Create: `scripts/export_naip_to_drive.py`
- Test: `tests/test_export_naip_to_drive.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_export_naip_to_drive.py
"""export_naip_to_drive 纯函数测试：网格加载/日期断言/导出参数/清单组装/状态过滤。"""
import json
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
```

- [ ] **Step 2: 运行确认失败**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py -v`
Expected: FAIL（`ModuleNotFoundError: No module named 'scripts.export_naip_to_drive'`）

- [ ] **Step 3: 最小实现（模块头 + 常量 + load_cells_doc）**

```python
# scripts/export_naip_to_drive.py
"""GEE NAIP 全火场导出器：CAMP 90 格网格灾前/灾后 NAIP -> Google Drive。

坐标保障：每格导出用 dimensions + crsTransform 锁定输出网格（不用 region+scale），
启动时用火场边界重算 bbox 并与 cells.json 断言一致。
日期保障：提交前逐格查询源景 system:time_start，断言 灾前 < 起火日 < 灾后，
provenance 写入 gee_drive_manifest.json（GEE 导出 tif 无自定义 tag）。

用法：
  python scripts/export_naip_to_drive.py --dry-run --cells r04:c04   # 单格干跑
  python scripts/export_naip_to_drive.py                              # 全量提交
  python scripts/export_naip_to_drive.py --monitor                    # 监控
  python scripts/export_naip_to_drive.py --retry-failed               # 重提失败格
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ---- 常量（与 spec 一致） ----
NAIP_COLLECTION = "USDA/NAIP/DOQQ"
BANDS = ["R", "G", "B", "N"]
FIRE_NAME = "CAMP"
FIRE_DATE = "2018-11-08"
GSD = 0.5998800239952009
DRIVE_FOLDER = "camp_full_fire_naip"
PHASES = ("before_2018", "after_2020")
# 时间窗严格以起火日为界（filterDate 右端 exclusive）
PHASE_WINDOWS = {
    "before_2018": ("2017-11-01", "2018-11-08"),
    "after_2020": ("2018-11-08", "2021-01-01"),
}
BBOX_TOL_M = 1e-3          # 与 download_full_fire_naip.plan_cells 的漂移容差一致
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CELLS_JSON = REPO_ROOT / "data/raw/naip_full/cells.json"
DEFAULT_GPKG = REPO_ROOT / "data/raw/mtbs_boundaries.gpkg"
DEFAULT_MANIFEST = REPO_ROOT / "data/raw/naip_full/gee_drive_manifest.json"
DEFAULT_STATE = REPO_ROOT / "data/raw/naip_full/gee_task_state.json"


def load_cells_doc(doc: dict) -> dict:
    """校验 cells.json 结构（schema_version/grid/cells 必备字段），原样返回。"""
    if doc.get("schema_version") != 1:
        raise ValueError(f"schema_version 不支持: {doc.get('schema_version')} != 1")
    grid = doc.get("grid") or {}
    for k in ("bbox_3857", "cell_size_m", "gsd", "rows", "cols"):
        if k not in grid:
            raise ValueError(f"grid 缺少字段: {k}")
    cells = doc.get("cells") or []
    expect = grid["rows"] * grid["cols"]
    if len(cells) != expect:
        raise ValueError(f"cells 数量 {len(cells)} != rows*cols {expect}")
    for c in cells:
        for k in ("id", "r", "c", "bounds_3857", "width_px", "height_px"):
            if k not in c:
                raise ValueError(f"cell {c.get('id')} 缺少字段: {k}")
    return doc
```

- [ ] **Step 4: 运行确认通过**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py -v`
Expected: 4 PASS

- [ ] **Step 5: Commit**

```bash
cd K:/code/global_wildfire/code && git add scripts/export_naip_to_drive.py tests/test_export_naip_to_drive.py && git commit -m "feat(gee): cells.json schema validation for Drive export"
```

---

### Task 2: 网格-火场边界一致性断言

**Files:**
- Modify: `scripts/export_naip_to_drive.py`
- Test: `tests/test_export_naip_to_drive.py`（追加）

- [ ] **Step 1: 写失败测试**

```python
# tests/test_export_naip_to_drive.py 追加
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
```

需在测试文件顶部补 `from pathlib import Path`。

- [ ] **Step 2: 运行确认失败**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py::TestAssertGridMatchesPerimeter -v`
Expected: FAIL（`ImportError: cannot import name 'assert_grid_matches_perimeter'`）

- [ ] **Step 3: 实现**

```python
# scripts/export_naip_to_drive.py 追加（Task 1 常量区后）
# CAMP 500m 缓冲网格既知 bbox（cells.json grid.bbox_3857 的锚定值，防运行时文件被改）
GRID_BBOX_CAMP_3857 = (
    -13556745.842912376, 4807280.54941062, -13508410.38639051, 4851604.0359647665,
)


def assert_grid_matches_perimeter(doc: dict, gpkg_path: Path, buffer_m: float = 500.0,
                                  tol: float = BBOX_TOL_M) -> None:
    """火场边界重算 3857 bbox/行列数，与 cells.json 断言一致（防网格漂移）。"""
    from scripts.download_full_fire_naip import compute_fire_bbox
    grid = doc["grid"]
    bbox = compute_fire_bbox(str(gpkg_path), fire_name=doc.get("fire_name", FIRE_NAME),
                             buffer_m=buffer_m)
    for a, b, label in zip(bbox, grid["bbox_3857"], "xmin ymin xmax ymax".split()):
        if abs(a - b) > tol:
            raise AssertionError(
                f"cells.json bbox 漂移（{label}）: 重算 {a} vs 清单 {b}（tol={tol}m）")
    rows = math.ceil((bbox[3] - bbox[1]) / grid["cell_size_m"])
    cols = math.ceil((bbox[2] - bbox[0]) / grid["cell_size_m"])
    if (rows, cols) != (grid["rows"], grid["cols"]):
        raise AssertionError(f"行列数不一致: 重算 {rows}x{cols} vs 清单 {grid['rows']}x{grid['cols']}")
```

注意：`compute_fire_bbox`（`download_full_fire_naip.py:101`）内部 `g.to_crs("EPSG:3857")` 后 `union.buffer(buffer_m).bounds`，行列 0 在最北/最西，与 cells.json 生成逻辑相同，故 1e-3m 容差足够（同库同算法的确定性重算）。

- [ ] **Step 4: 运行确认通过**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py -v`
Expected: 全部 PASS（含 Task 1 的 4 个）

- [ ] **Step 5: Commit**

```bash
cd K:/code/global_wildfire/code && git add scripts/export_naip_to_drive.py tests/test_export_naip_to_drive.py && git commit -m "feat(gee): perimeter-based grid drift assertion"
```

---

### Task 3: 日期时相断言（纯函数）

**Files:**
- Modify: `scripts/export_naip_to_drive.py`
- Test: `tests/test_export_naip_to_drive.py`（追加）

- [ ] **Step 1: 写失败测试**

```python
# tests/test_export_naip_to_drive.py 追加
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
        from scripts.export_naip_to_drive import PHASE_WINDOWS
        assert PHASE_WINDOWS["before_2018"][1] == FIRE_DATE
        assert PHASE_WINDOWS["after_2020"][0] == FIRE_DATE
```

需在测试文件顶部补 `from datetime import datetime, timezone`。

- [ ] **Step 2: 运行确认失败**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py::TestCheckDates -v`
Expected: FAIL（`ImportError: cannot import name 'check_dates'`）

- [ ] **Step 3: 实现**

```python
# scripts/export_naip_to_drive.py 追加
def _ms_to_date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def check_dates(scenes: list[dict], phase: str, fire_epoch_ms: int) -> dict:
    """纯函数：断言该格源景全部位于起火日的正确一侧，返回 provenance 记录。

    scenes: [{"id": str, "time_ms": int}]。任何违规抛 ValueError（调用方跳过该格，
    绝不静默导出错误时相）。
    """
    if not scenes:
        raise ValueError("无 NAIP 覆盖")
    is_before = phase.startswith("before")
    bad = [s for s in scenes if (s["time_ms"] >= fire_epoch_ms) == is_before]
    if bad:
        raise ValueError(
            f"时相违规: {phase} 含起火日{'后' if is_before else '前'}拍摄的场景 "
            f"{[s['id'] for s in bad]}")
    return {
        "timing_class": "pre_fire" if is_before else "post_fire",
        "timing_basis": "system:time_start",
        "source_scene_ids": sorted(s["id"] for s in scenes),
        "acquisition_dates": sorted(_ms_to_date(s["time_ms"]) for s in scenes),
    }
```

- [ ] **Step 4: 运行确认通过**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py -v`
Expected: 全部 PASS

- [ ] **Step 5: Commit**

```bash
cd K:/code/global_wildfire/code && git add scripts/export_naip_to_drive.py tests/test_export_naip_to_drive.py && git commit -m "feat(gee): per-cell acquisition-date phase assertion"
```

---

### Task 4: 确定性导出参数构造（纯函数）

**Files:**
- Modify: `scripts/export_naip_to_drive.py`
- Test: `tests/test_export_naip_to_drive.py`（追加）

- [ ] **Step 1: 写失败测试**

```python
# tests/test_export_naip_to_drive.py 追加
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
        assert set(cfg) == {"description", "fileNamePrefix", "folder", "crs",
                             "crsTransform", "dimensions", "maxPixels"}

    def test_edge_cell_partial_dims(self):
        from scripts.export_naip_to_drive import build_export_config
        cell = {"r": 8, "c": 9, "bounds_3857": [0.0, 0.0, 3335.0, 4323.0],
                "width_px": 5560, "height_px": 7207}
        cfg = build_export_config(cell, "after_2020", gsd=0.6, folder="f")
        assert cfg["dimensions"] == "5560x7207"
```

- [ ] **Step 2: 运行确认失败**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py::TestBuildExportConfig -v`
Expected: FAIL（`ImportError`）

- [ ] **Step 3: 实现**

```python
# scripts/export_naip_to_drive.py 追加
def build_export_config(cell: dict, phase: str, gsd: float = GSD,
                        folder: str = DRIVE_FOLDER) -> dict:
    """构造 toDrive 导出参数。dimensions+crsTransform 锁定网格（无 region/scale，
    边缘格用 cells.json 的实际像素数），origin=格左上角。fileDimensions=8448
    （shardSize 256 的倍数、≥8335、≤10000）防止单文件超限被 EE 自动切片改名。"""
    xmin, _ymin, _xmax, ymax = cell["bounds_3857"]
    name = f"{FIRE_NAME.lower()}_r{cell['r']:02d}_c{cell['c']:02d}_{phase}"
    return {
        "description": name,
        "fileNamePrefix": name,
        "folder": folder,
        "crs": "EPSG:3857",
        "crsTransform": [gsd, 0.0, xmin, 0.0, -gsd, ymax],
        "dimensions": f"{cell['width_px']}x{cell['height_px']}",
        "maxPixels": 10_000_000_000,
        "fileDimensions": 8448,
    }
```

**Task 4 修订（2026-12-02，Task 4 质量审查 Critical #1 / Minor #4 采纳）**：在返回 dict 中加入 `"fileDimensions": 8448`——满格 8335×8335×4 波段 uint8 原始约 278MB，超过 EE Drive 单文件默认上限（1<<28=268MB），未指定 fileDimensions 时会被自动切成多个 `prefix-yMin-xMin` 文件，破坏 180 文件契约与 verify 存在性检查；8448 是 256 的倍数且 ≥8335，图像会被裁剪回整格 → 恰好一个文件。同时 `name` 前缀改由 `FIRE_NAME.lower()` 派生。对应地，`test_exact_config` 追加断言 `cfg["fileDimensions"] == 8448`，键集合断言改为：

```python
        assert set(cfg) == {"description", "fileNamePrefix", "folder", "crs",
                             "crsTransform", "dimensions", "maxPixels", "fileDimensions"}
```

- [ ] **Step 4: 运行确认通过**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py -v`
Expected: 全部 PASS

- [ ] **Step 5: Commit**

```bash
cd K:/code/global_wildfire/code && git add scripts/export_naip_to_drive.py tests/test_export_naip_to_drive.py && git commit -m "feat(gee): deterministic per-cell toDrive config (crsTransform+dimensions)"
```

---

### Task 5: EE 薄层 + manifest 组装（纯函数部分 TDD）

**Task 5 修订（2026-12-02，Task 4 质量审查 Important #3 采纳）**：除下列任务内容外，还需给 `load_cells_doc` 增加语义校验（防止重生的 cells.json 携带不同 GSD/格宽时，导出仍用模块常量造成内外不一致），并在模块常量区加 `CELL_SIZE_M = 5000.0`：

```python
# load_cells_doc 的 schema 校验循环后追加：
    if abs(grid["gsd"] - GSD) > 1e-12:
        raise ValueError(f"grid gsd {grid['gsd']} != 模块常量 {GSD}")
    if abs(grid["cell_size_m"] - CELL_SIZE_M) > 1e-9:
        raise ValueError(f"cell_size_m {grid['cell_size_m']} != {CELL_SIZE_M}")
```

对应追加 2 个测试（`TestLoadCellsDoc` 内）：

```python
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
```


**Files:**
- Modify: `scripts/export_naip_to_drive.py`
- Test: `tests/test_export_naip_to_drive.py`（追加）

- [ ] **Step 1: 写失败测试**

```python
# tests/test_export_naip_to_drive.py 追加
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
```

- [ ] **Step 2: 运行确认失败**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py::TestManifestEntry -v`
Expected: FAIL（`ImportError`）

- [ ] **Step 3: 实现（纯函数 manifest_entry + EE 薄层，薄层不写单元测试，由 Task 9 集成验证）**

```python
# scripts/export_naip_to_drive.py 追加
def manifest_entry(cell: dict, phase: str, provenance: dict) -> dict:
    """manifest 单条记录：期望规格（供 verify 脚本核对）+ 日期 provenance。"""
    return {
        "drive_file": f"camp_r{cell['r']:02d}_c{cell['c']:02d}_{phase}.tif",
        "cell_id": cell["id"],
        "phase": phase,
        "fire_name": FIRE_NAME,
        "fire_date": FIRE_DATE,
        "expected": {
            "crs": "EPSG:3857", "bands": list(BANDS), "dtype": "uint8",
            "gsd": GSD, "bounds_3857": list(cell["bounds_3857"]),
            "width_px": cell["width_px"], "height_px": cell["height_px"],
        },
        "provenance": provenance,
    }


# ---- EE 薄层（网络边界，无单元测试；Task 9 集成放行） ----
def init_ee(project: str | None = None) -> None:
    import ee
    ee.Initialize(project=project)  # None -> 用 earthengine set_project 的默认项目


def _cell_region(cell_bounds: list[float]):
    import ee
    return ee.Geometry.Rectangle(cell_bounds, proj="EPSG:3857", geodesic=False)


def cell_scenes(cell_bounds: list[float], phase: str) -> list[dict]:
    """查询覆盖该格的源景 id+time_ms（窗口由 PHASE_WINDOWS 界定，右端 exclusive）。"""
    import ee
    w0, w1 = PHASE_WINDOWS[phase]
    col = (ee.ImageCollection(NAIP_COLLECTION)
           .filterBounds(_cell_region(cell_bounds))
           .filterDate(w0, w1))
    ids = col.aggregate_array("system:id").getInfo()
    times = col.aggregate_array("system:time_start").getInfo()
    return [{"id": i, "time_ms": t} for i, t in zip(ids, times)]


def build_mosaic(cell_bounds: list[float], phase: str):
    """该格该时相的 RGBN uint8 mosaic（覆盖外填 0，与既有 nodata=0 约定一致）。"""
    import ee
    w0, w1 = PHASE_WINDOWS[phase]
    return (ee.ImageCollection(NAIP_COLLECTION)
            .filterBounds(_cell_region(cell_bounds))
            .filterDate(w0, w1)
            .mosaic()
            .select(BANDS)
            .unmask(0)
            .toUint8())


def submit_cell(mosaic, config: dict) -> str:
    """提交 toDrive 任务，返回 task_id。"""
    import ee
    task = ee.batch.Export.image.toDrive(image=mosaic, **config)
    task.start()
    return task.id
```

- [ ] **Step 4: 运行确认通过**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py -v`
Expected: 全部 PASS

- [ ] **Step 5: Commit**

```bash
cd K:/code/global_wildfire/code && git add scripts/export_naip_to_drive.py tests/test_export_naip_to_drive.py && git commit -m "feat(gee): manifest entry + thin EE layer (scenes/mosaic/submit)"
```

---

### Task 6: 状态过滤 + CLI + 监控主流程

**Files:**
- Modify: `scripts/export_naip_to_drive.py`
- Test: `tests/test_export_naip_to_drive.py`（追加）

- [ ] **Step 1: 写失败测试**

```python
# tests/test_export_naip_to_drive.py 追加
class TestStateFilters:
    def _state(self):
        return {"tasks": {
            "camp_r00_c00_before_2018": {"last_state": "COMPLETED", "task_id": "T1"},
            "camp_r00_c00_after_2020": {"last_state": "FAILED", "task_id": "T2",
                                        "error_message": "boom"},
            "camp_r00_c01_before_2018": {"last_state": "RUNNING", "task_id": "T3"},
        }}

    def test_pending_descriptions_skip_done(self):
        from scripts.export_naip_to_drive import pending_descriptions
        want = ["camp_r00_c01_before_2018", "camp_r00_c00_after_2020",
                "camp_r00_c00_before_2018"]
        assert pending_descriptions(self._state(), want) == [
            "camp_r00_c01_before_2018", "camp_r00_c00_after_2018"]

    def test_retryable(self):
        from scripts.export_naip_to_drive import retryable_descriptions
        assert retryable_descriptions(self._state()) == ["camp_r00_c00_after_2020"]

    def test_update_state_with_tasks(self):
        from scripts.export_naip_to_drive import update_state_with_tasks
        st = self._state()
        tl = [{"id": "T3", "state": "COMPLETED", "error_message": None},
              {"id": "T2", "state": "FAILED", "error_message": "still boom"}]
        assert update_state_with_tasks(st, tl) is True
        assert st["tasks"]["camp_r00_c01_before_2018"]["last_state"] == "COMPLETED"
        assert update_state_with_tasks(st, tl) is False  # 幂等：再跑无变化
```

- [ ] **Step 2: 运行确认失败**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py::TestStateFilters -v`
Expected: FAIL（`ImportError`）

- [ ] **Step 3: 实现（过滤纯函数 + main/monitor CLI）**

```python
# scripts/export_naip_to_drive.py 追加
TERMINAL_OK = "COMPLETED"
TERMINAL_BAD = {"FAILED", "CANCELLED"}
ACTIVE = {"READY", "RUNNING"}
FIRE_EPOCH_MS = int(datetime(2018, 11, 8, tzinfo=timezone.utc).timestamp() * 1000)


def pending_descriptions(state: dict, want: list[str]) -> list[str]:
    """want 中尚未成功完成的 description（保持 want 顺序）。"""
    return [d for d in want
            if state.get("tasks", {}).get(d, {}).get("last_state") != TERMINAL_OK]


def retryable_descriptions(state: dict) -> list[str]:
    """state 中终态失败、可重提的 description（字典序）。"""
    tasks = state.get("tasks", {})
    return sorted(d for d, t in tasks.items() if t.get("last_state") in TERMINAL_BAD)


def update_state_with_tasks(state: dict, task_list: list[dict]) -> bool:
    """用 getTaskList 结果更新 state，返回是否发生变更（幂等）。"""
    by_id = {t["id"]: t for t in task_list}
    changed = False
    for d, rec in state.get("tasks", {}).items():
        t = by_id.get(rec.get("task_id"))
        if not t:
            continue
        new = t.get("state")
        if new and new != rec.get("last_state"):
            rec["last_state"] = new
            rec["error_message"] = t.get("error_message")
            rec["updated_at"] = datetime.now(tz=timezone.utc).isoformat()
            changed = True
    return changed


def _load_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def select_cells(doc: dict, spec: str | None) -> list[dict]:
    """--cells 子集选择（r0:r3,c0:c5 语法，与 ImageServer 下载器一致）。"""
    if not spec:
        return list(doc["cells"])
    from scripts.download_full_fire_naip import parse_cells_spec
    r0, r1, c0, c1 = parse_cells_spec(spec, doc["grid"]["rows"], doc["grid"]["cols"])
    return [c for c in doc["cells"] if r0 <= c["r"] < r1 and c0 <= c["c"] < c1]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cells-json", type=Path, default=DEFAULT_CELLS_JSON)
    p.add_argument("--gpkg", type=Path, default=DEFAULT_GPKG)
    p.add_argument("--buffer-m", type=float, default=500.0)
    p.add_argument("--folder", default=DRIVE_FOLDER)
    p.add_argument("--project", default=None, help="GEE 项目 ID（默认用 earthengine set_project 的默认）")
    p.add_argument("--cells", default=None, help="子集，如 r04:c04 或 r0:r9,c0:c10")
    p.add_argument("--dry-run", action="store_true", help="预检+打印配置，不提交任务")
    p.add_argument("--monitor", action="store_true", help="轮询任务状态直到全部终态")
    p.add_argument("--retry-failed", action="store_true", help="仅重提 FAILED/CANCELLED 的格")
    p.add_argument("--poll-seconds", type=int, default=60)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--state", type=Path, default=DEFAULT_STATE)
    args = p.parse_args(argv)

    doc = load_cells_doc(_load_json(args.cells_json, None) or {})
    assert_grid_matches_perimeter(doc, args.gpkg, buffer_m=args.buffer_m)
    cells = select_cells(doc, args.cells)
    print(f"网格校验通过: {doc['grid']['rows']}x{doc['grid']['cols']}, 本次 {len(cells)} 格")

    state = _load_json(args.state, {"tasks": {}})
    state.setdefault("tasks", {})
    manifest = _load_json(args.manifest, {"entries": {}})
    manifest.setdefault("entries", {})

    if args.monitor:
        return _monitor_loop(state, args)

    if args.retry_failed:
        descriptions = retryable_descriptions(state)
        todo = [(c, ph) for c in cells for ph in PHASES
                if f"camp_r{c['r']:02d}_c{c['c']:02d}_{ph}" in set(descriptions)]
        print(f"重提 {len(todo)} 个格时相: {sorted(descriptions)}")
    else:
        all_d = [f"camp_r{c['r']:02d}_c{c['c']:02d}_{ph}" for c in cells for ph in PHASES]
        todo = [(c, ph) for c in cells for ph in PHASES
                if f"camp_r{c['r']:02d}_c{c['c']:02d}_{ph}"
                in set(pending_descriptions(state, all_d))]
        print(f"待提交 {len(todo)} 格时相（跳过已完成）")

    init_ee(args.project)
    n_ok = n_skip = 0
    for cell, phase in todo:
        cfg = build_export_config(cell, phase, folder=args.folder)
        try:
            scenes = cell_scenes(cell["bounds_3857"], phase)
            prov = check_dates(scenes, phase, FIRE_EPOCH_MS)
        except ValueError as e:
            print(f"[SKIP] {cfg['description']}: {e}")
            n_skip += 1
            continue
        manifest["entries"][cfg["description"]] = manifest_entry(cell, phase, prov)
        if args.dry_run:
            print(f"[DRY] {cfg['description']} scenes={prov['source_scene_ids']} "
                  f"dates={prov['acquisition_dates']} dims={cfg['dimensions']}")
            n_ok += 1
            continue
        task_id = submit_cell(build_mosaic(cell["bounds_3857"], phase), cfg)
        state["tasks"][cfg["description"]] = {
            "task_id": task_id, "cell_id": cell["id"], "phase": phase,
            "last_state": "SUBMITTED",
            "submitted_at": datetime.now(tz=timezone.utc).isoformat(),
            "error_message": None,
        }
        print(f"[SUBMIT] {cfg['description']} -> task {task_id}")
        n_ok += 1

    from scripts.download_full_fire_naip import write_json_atomic
    write_json_atomic(args.manifest, manifest)
    write_json_atomic(args.state, state)
    print(f"完成: 提交/干跑 {n_ok}, 预检跳过 {n_skip}")
    if not args.dry_run and n_ok:
        print("用 --monitor 查看进度; 下载后运行 scripts/verify_naip_drive_export.py")
    return 0


def _monitor_loop(state: dict, args) -> int:
    init_ee(args.project)
    import ee
    from scripts.download_full_fire_naip import write_json_atomic
    watched = [d for d, t in state["tasks"].items()
               if t.get("last_state") not in ({TERMINAL_OK} | TERMINAL_BAD)]
    print(f"监控 {len(watched)} 个任务，每 {args.poll_seconds}s 轮询")
    while True:
        tl = ee.data.getTaskList()
        changed = update_state_with_tasks(state, tl)
        counts = {}
        for t in state["tasks"].values():
            counts[t["last_state"]] = counts.get(t["last_state"], 0) + 1
        print(f"[{datetime.now():%H:%M:%S}] {counts}")
        write_json_atomic(args.state, state)
        active = sum(counts.get(s, 0) for s in ACTIVE | {"SUBMITTED"})
        if changed and active == 0:
            break
        if active == 0:
            break
        time.sleep(args.poll_seconds)
    failed = [d for d, t in state["tasks"].items() if t["last_state"] in TERMINAL_BAD]
    if failed:
        print(f"失败 {len(failed)}: {sorted(failed)}；用 --retry-failed 重提")
        return 1
    print("全部 COMPLETED。请到 Drive 下载后运行校验脚本。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: 运行确认通过 + CLI smoke**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py -v && python scripts/export_naip_to_drive.py --help`
Expected: 测试全 PASS；`--help` 打印用法无异常

- [ ] **Step 5: Commit**

```bash
cd K:/code/global_wildfire/code && git add scripts/export_naip_to_drive.py tests/test_export_naip_to_drive.py && git commit -m "feat(gee): submit/monitor/retry CLI with resumable state"
```

---

### Task 7: requirements 更新 + 单格干跑集成冒烟

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: requirements.txt 追加一行**

```
earthengine-api>=1.7  # scripts/export_naip_to_drive.py（GEE Drive 导出）
```

- [ ] **Step 2: 单格干跑（网络集成，验证 EE 查询+日期预检+网格断言全链路）**

Run: `cd K:\code\global_wildfire\code && python scripts/export_naip_to_drive.py --cells r04:c04 --dry-run`
Expected: 打印 `网格校验通过: 9x10, 本次 1 格`；两行 `[DRY] camp_r04_c04_before_2018 ... dates=['2018-07-1x']` 与 `[DRY] camp_r04_c04_after_2020 ... dates=['2020-07-0x']`；`完成: 提交/干跑 2, 预检跳过 0`；`gee_drive_manifest.json` 生成且含 2 条 entry。若 GEE 查询报错，按报错修 EE 薄层后重跑（不入库中间态）。

- [ ] **Step 3: Commit**

```bash
cd K:/code/global_wildfire/code && git add requirements.txt && git commit -m "chore: add earthengine-api dependency"
```

---

### Task 8: 校验脚本 verify_naip_drive_export.py（全 TDD）

**Files:**
- Create: `scripts/verify_naip_drive_export.py`
- Test: `tests/test_verify_naip_drive_export.py`

- [ ] **Step 1: 写失败测试**

```python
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
        entry = {"phase": "before_2018", "fire_date": "2018-11-08",
                 "provenance": {"acquisition_dates": ["2018-07-17", "2018-07-21"]}}
        assert date_cross_check(entry) is None
        bad = {"phase": "before_2018", "fire_date": "2018-11-08",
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
```

- [ ] **Step 2: 运行确认失败**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_verify_naip_drive_export.py -v`
Expected: FAIL（`ModuleNotFoundError`）

- [ ] **Step 3: 实现完整脚本**

```python
# scripts/verify_naip_drive_export.py
"""GEE NAIP Drive 导出下载后校验：坐标/波段/尺寸/dtype/GSD/日期三方核对。

用法：
  python scripts/verify_naip_drive_export.py <下载目录> \
      --manifest data/raw/naip_full/gee_drive_manifest.json
输出 verification_report.csv（同目录），任一 FAIL 退出码非 0。
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

BOUNDS_TOL_M = 1e-6
GSD_TOL_M = 1e-9


def check_raster(path: Path, exp: dict) -> list[dict]:
    """单文件坐标/波段/尺寸检查；返回 issue 列表（空=全过）。"""
    issues = []

    def fail(check, detail):
        issues.append({"file": path.name, "check": check, "status": "FAIL",
                       "detail": detail})

    try:
        import rasterio
        with rasterio.open(path) as ds:
            if ds.crs is None or ds.crs.to_string() != exp["crs"]:
                fail("crs", f"{ds.crs} != {exp['crs']}")
            if ds.count != len(exp["bands"]):
                fail("band_count", f"{ds.count} != {len(exp['bands'])}")
            elif any(d != exp["dtype"] for d in ds.dtypes):
                fail("dtype", f"{ds.dtypes} != {exp['dtype']}")
            if (ds.width, ds.height) != (exp["width_px"], exp["height_px"]):
                fail("size", f"{ds.width}x{ds.height} != "
                             f"{exp['width_px']}x{exp['height_px']}")
            t = ds.transform
            if abs(t.a - exp["gsd"]) > GSD_TOL_M or abs(t.e + exp["gsd"]) > GSD_TOL_M:
                fail("gsd", f"transform {t.a}/{t.e} != ±{exp['gsd']}")
            xmin, ymin, xmax, ymax = exp["bounds_3857"]
            if abs(t.c - xmin) > BOUNDS_TOL_M or abs(t.f - ymax) > BOUNDS_TOL_M:
                fail("origin", f"origin ({t.c},{t.f}) != ({xmin},{ymax})")
            b = ds.bounds
            # 左/上（origin）严格 1e-6；右/下由 origin+dims*gsd 派生——cells.json 的
            # width_px=round(w/gsd)，名义 bounds 与导出网格右/下边可差半像元
            # （Task 4 质量审查 Important #2：36 个边缘格在 1e-6 全边容差下会系统性误报）
            half_px = exp["gsd"] / 2 + 1e-6
            if abs(b.left - xmin) > BOUNDS_TOL_M or abs(b.top - ymax) > BOUNDS_TOL_M:
                fail("bounds", f"left/top {(b.left, b.top)} != {(xmin, ymax)}")
            if abs(b.right - xmax) > half_px or abs(b.bottom - ymin) > half_px:
                fail("bounds", f"right/bottom {(b.right, b.bottom)} != "
                               f"{(xmax, ymax)} (±{half_px:.4f}m 半像元)")
    except Exception as e:  # 文件损坏/缺band等
        fail("open", repr(e))
    return issues


def check_adjacency(exps: list[dict], phase_key) -> list[dict]:
    """同时相内相邻格无缝无重叠检查（按 bounds 空间关系，容差 1e-3m）。"""
    tol = 1e-3
    issues = []
    groups = defaultdict(list)
    for e in exps:
        groups[phase_key(e)].append(e)
    for phase, es in groups.items():
        by_row = defaultdict(list)
        for e in es:
            by_row[round(e["bounds_3857"][1], 3)].append(e)  # 同 ymin 视为同排
        for ymin, row in by_row.items():
            row.sort(key=lambda e: e["bounds_3857"][0])
            for a, b in zip(row, row[1:]):
                gap = b["bounds_3857"][0] - a["bounds_3857"][2]
                if abs(gap) > tol:
                    issues.append({"check": "adjacency", "status": "FAIL",
                                   "detail": f"{phase} 排 ymin={ymin} 格缝 {gap:+.6f}m"})
    return issues


def nir_heuristic(path: Path, warn_threshold: float = 1.0) -> str | None:
    """波段序启发式：抽稀读全图，均值 N 应 > R（植被主导的乡村火场）。仅 WARN。"""
    try:
        import numpy as np
        import rasterio
        with rasterio.open(path) as ds:
            small = ds.read(out_shape=(ds.count, 256, 256))
        if small.shape[0] < 4:
            return None
        r_mean, n_mean = float(small[0].mean()), float(small[3].mean())
        if n_mean <= r_mean * warn_threshold:
            return (f"WARN: NIR({n_mean:.1f}) <= R({r_mean:.1f})，"
                    f"波段序可能异常（不判 FAIL）")
        return None
    except Exception:
        return None


def date_cross_check(entry: dict) -> str | None:
    """文件名年份 ↔ phase ↔ provenance 日期 ↔ 起火日 三方核对。"""
    m = re.search(r"_(before|after)_(\d{4})\.tif$", entry["drive_file"])
    if not m:
        return f"FAIL: 文件名不含时相/年份: {entry['drive_file']}"
    kind, year = m.group(1), m.group(2)
    if f"{kind}_{year}" != entry["phase"]:
        return f"FAIL: 文件名 {kind}_{year} != phase {entry['phase']}"
    fire = entry["fire_date"]
    for d in entry["provenance"]["acquisition_dates"]:
        if kind == "before" and not (d < fire and d.startswith(year)):
            return f"FAIL: 灾前日期 {d} 违规（fire={fire}, year={year}）"
        if kind == "after" and not (d > fire and d.startswith(year)):
            return f"FAIL: 灾后日期 {d} 违规（fire={fire}, year={year}）"
    return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="GEE NAIP Drive 导出下载后校验")
    p.add_argument("download_dir", type=Path)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--report", type=Path, default=None)
    args = p.parse_args(argv)

    import json
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    report_path = args.report or (args.download_dir / "verification_report.csv")

    rows, n_fail, n_warn, n_missing = [], 0, 0, 0
    exps_by_file = {}
    for desc, entry in sorted(entries.items()):
        f = args.download_dir / entry["drive_file"]
        exps_by_file[entry["drive_file"]] = entry["expected"]
        if not f.exists():
            rows.append({"file": entry["drive_file"], "check": "exists",
                         "status": "FAIL", "detail": "文件缺失"})
            n_fail += 1
            n_missing += 1
            continue
        for issue in check_raster(f, entry["expected"]):
            rows.append(issue)
            n_fail += 1
        msg = date_cross_check(entry)
        if msg:
            rows.append({"file": entry["drive_file"], "check": "dates",
                         "status": "FAIL", "detail": msg})
            n_fail += 1
        w = nir_heuristic(f)
        if w:
            rows.append({"file": entry["drive_file"], "check": "band_order",
                         "status": "WARN", "detail": w})
            n_warn += 1
        if not any(r["file"] == entry["drive_file"] and r["status"] == "FAIL"
                   for r in rows):
            rows.append({"file": entry["drive_file"], "check": "*",
                         "status": "PASS", "detail": ""})

    for issue in check_adjacency(list(exps_by_file.values()),
                                 phase_key=lambda e: re.sub(r"\d{4}", "",
                                     next(k for k, v in exps_by_file.items()
                                          if v is e))):
        rows.append({"file": "(grid)", **issue})
        n_fail += 1

    with open(report_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "check", "status", "detail"])
        w.writeheader()
        w.writerows(rows)
    total = len(entries)
    print(f"校验 {total} 个文件: FAIL={n_fail} (缺失 {n_missing}), WARN={n_warn}")
    print(f"报告: {report_path}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
```

**实现注意（工程师必读）：**
1. `check_adjacency` 的 `phase_key` 在 `main` 中通过 `re.sub(r"\d{4}", "", 文件名)` 消除年份（`camp_r00_c00_before` vs `..._after`），使灾前/灾后分别组内检查。单测直接传自定义 lambda。
2. `nir_heuristic` 返回 None 或 "WARN: ..." 字符串，绝不产生 FAIL（设计如此，启发式不误杀）。
3. `check_raster` 中 `import rasterio` 放函数内：与 conftest 的 `ensure_dlls()` 前置引导顺序兼容（rasterio 依赖 DLL 加载）。

**Task 8 修订（2026-12-02，Task 4 质量审查采纳）**：

(a) bounds 容差已按上文改为「左/上严格 1e-6，右/下 ±半像元」（`half_px = exp["gsd"]/2 + 1e-6`）。对应追加 2 个测试：

```python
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
```

(b) `main()` 在逐条校验后追加「目录意外文件」防护（捕捉 EE 切片产物 `prefix-yMin-xMin`、重试残留副本）：

```python
    # 目录里不应存在的文件（EE 自动切片产物 / 重试残留，均破坏 180 文件契约）
    known = {e["drive_file"] for e in entries.values()}
    for extra in sorted(args.download_dir.glob("*.tif")):
        if extra.name not in known:
            rows.append({"file": extra.name, "check": "unexpected_file",
                         "status": "FAIL", "detail": "不在 manifest 中（疑似 EE 切片/残留副本）"})
            n_fail += 1
```

（注意：`verification_report.csv` 写在下载目录，glob 仅匹配 `*.tif`，不会自匹配。）

- [ ] **Step 4: 运行确认通过**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_verify_naip_drive_export.py -v`
Expected: 全部 PASS

- [ ] **Step 5: 全套回归 + Commit**

Run: `cd K:\code\global_wildfire\code && python -m pytest tests/test_export_naip_to_drive.py tests/test_verify_naip_drive_export.py -v`
Expected: 全部 PASS

```bash
cd K:/code/global_wildfire/code && git add scripts/verify_naip_drive_export.py tests/test_verify_naip_drive_export.py && git commit -m "feat(gee): post-download verification (coords/bands/dates/adjacency)"
```

---

### Task 9: 集成放行（三段门禁，需网络与用户参与）

**Files:** 无新文件（运行验证）

- [ ] **Step 1: 单格真实导出**

Run: `cd K:\code\global_wildfire\code && python scripts/export_naip_to_drive.py --cells r04:c04`
Expected: `[SUBMIT] camp_r04_c04_before_2018 -> task XXX` 与 after 两行；`gee_task_state.json` 含 2 条 SUBMITTED

- [ ] **Step 2: 监控至完成**

Run: `cd K:\code\global_wildfire\code && python scripts/export_naip_to_drive.py --monitor`
Expected: 轮询打印至 `全部 COMPLETED`（单格约 5–15 分钟）

- [ ] **Step 3: 用户从 Drive 下载（人工动作，不可自动化）**

用户在浏览器打开 Drive → 文件夹 `camp_full_fire_naip` → 下载 `camp_r04_c04_before_2018.tif`、`camp_r04_c04_after_2020.tif` 到本机目录（如 `K:\code\global_wildfire\data\drive_downloads\`）。

- [ ] **Step 4: 单格校验**

Run: `cd K:\code\global_wildfire\code && python scripts/verify_naip_drive_export.py <下载目录> --manifest data/raw/naip_full/gee_drive_manifest.json`
Expected: `FAIL=0`；两文件 PASS；报告 CSV 生成。任何 FAIL → 停下按 systematic-debugging 排查（对照 issue 的 check/detail），修复后重走 Step 1–4。

- [ ] **Step 5: 全量 180 格导出（放行后执行）**

Run: `cd K:\code\global_wildfire\code && python scripts/export_naip_to_drive.py && python scripts/export_naip_to_drive.py --monitor`
Expected: 180 任务提交；监控至全部终态（预估 1.5–3 小时）；如有 FAILED 用 `--retry-failed`。完成后用户下载全部文件到同一目录，重跑 Step 4 校验命令，`FAIL=0` 为最终验收。

- [ ] **Step 6: 收尾提交（状态文件不入库）**

确认 `.gitignore` 已忽略 `data/raw/naip_full/gee_*`（若未忽略则追加，manifest 含机器路径属运行时产物）。不提交运行时 JSON。

```bash
cd K:/code/global_wildfire/code && git status --short   # 确认无意外未跟踪文件后无需提交
```

---

## Self-Review 记录

- **Spec 覆盖**：spec §3 组件（Task 1/5/6 导出脚本、Task 8 校验脚本、manifest/state）✓；§4 网格断言+确定性参数（Task 2/4）✓；§5 三层日期校验（Task 3 预检、Task 5 manifest 留痕、Task 8 date_cross_check）✓；§6 坐标/波段/邻接/NIR（Task 8）✓；§7 任务管理与重试（Task 6）✓；§8 分阶段放行（Task 7 干跑、Task 9 单格→全量）✓；§9 验收标准映射到 Task 9 Step 5 ✓。
- **占位符扫描**：无 TBD/TODO；所有代码步骤含完整代码 ✓。
- **类型一致性**：`check_dates`/`build_export_config`/`manifest_entry`/`pending_descriptions` 等命名在 Task 6 main 中调用处与定义处一致；`_mini_doc`/`_exp`/`_write_tif` 夹具在各自测试文件内定义 ✓。
- **已知取舍**：EE 薄层（`cell_scenes`/`build_mosaic`/`submit_cell`）不做单元测试（网络边界），由 Task 7 干跑与 Task 9 集成覆盖——这是 spec §8 的分阶段放行设计。
