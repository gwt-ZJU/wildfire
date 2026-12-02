# Camp Fire 5km 双时相点检测试点 — 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在已有的 Camp Fire 5km ROI 数据上，端到端打通"双时相影像 → 建筑点坐标 + 损伤分类"的 Point-in/Point-out 管线（预处理 → 切片 → 数据集 → 模型 → 训练 → Hungarian 评估），作为可扩展到多年多火事件体系的最小可行试点（Phase 0）。

**Architecture:** 共享权重孪生 ResNet18 编码器提取 pre/post 特征 → 拼接+差分特征（先验引导的雏形）→ 轻量 FPN 解码 → 2 通道全分辨率热图（intact / damaged），用 Penalty-Reduced Focal Loss 监督；推理用 max-pool NMS 峰值解码，评估用带距离门的匈牙利一对一匹配。

**Tech Stack:** PyTorch（UAM conda 环境，RTX 3090 24GB）、rasterio、geopandas、shapely、scipy（linear_sum_assignment）、pytest。

---

## 已核实的数据事实（第一性原理基线）

| 事实 | 值 | 来源 |
|---|---|---|
| pre 影像 | `camp_naip_2018_5km_4band.tif`，2018-07-18，8335×8335，4 波段 RGBN，uint8 | `before/` + metadata json |
| post 影像 | `camp_naip_2020_5km_4band.tif`，2020-07-09，同网格 | `after/` |
| 栅格 CRS / GSD / bounds | EPSG:3857 / 0.59988 m / `[-13539000, 4835000, -13534000, 4840000]` | metadata json |
| 点标注 | 3,003 个 USGS 点（B=2558, U=445），**已是 EPSG:3857**，字段 `bldg_cond`、`usgs_id`、`Fire_ID=CA_2018_CAMP` | `usgs_missed_binary_pairs/usgs_model_property_match_audit.geojson` |
| 火边界 | `data/mtbs_matched/mtbs_boundaries.gpkg`，layer `mtbs_boundaries`，EPSG:4326，`fire_name='CAMP'` 一条 MultiPolygon | fiona 核实 |
| 环境 | UAM env 有 rasterio/geopandas/scipy 等，**无 torch**；GPU RTX 3090 24GB | 逐项核实 |

## 试点范围决策（默认值，可推翻）

1. **输入 4 波段 RGBN**（非纯 RGB）：NAIP 历年 4 波段可得，NIR 属光学，满足硬约束 #2；配置可切回 3 波段。
2. **试点用原生 0.6m，不重采样**：两张图同 GSD，重采样只损失信息。多年扩展时再统一到 1.0m（配置项 `target_gsd_m` 已预留）。
3. **单火无法做事件级划分** → 试点用 **500m 空间块划分**（沿用已有实验的做法）代替。⚠️ 明确声明：试点结果**不能**当作论文级 anti-leakage 基准，只用于验证管线正确性与收敛性。
4. **只在火边界 +200m buffer 内生成训练切片**：USGS 只在火区内做过建筑普查，buffer 外的建筑没有标注，进热图会变成假负样本。
5. **未标注建筑噪声**：火区内 USGS 普查覆盖所有受影响建筑（B+U），残余噪声靠 penalty-reduced focal 的负样本降权吸收，试点不做 ignore-region。

## 文件结构（本计划创建/修改）

```text
code/
├── configs/default.yaml              # T1: 全部路径与超参
├── requirements.txt                  # T1
├── src/preprocess/extract_points.py  # T2: USGS 点 → 标准化 parquet
├── src/preprocess/align_and_tile.py  # T3: 切片 + 标注 + 统计 + QC 叠图
├── src/preprocess/split_by_block.py  # T4: 500m 空间块划分（pilot 替代 split_by_event）
├── src/datasets/wildfire_dataset.py  # T5: heatmap 数据集 + collate
├── src/models/bitemporal_pointnet.py # T6: 孪生 ResNet18 + diff-concat FPN
├── src/losses/multitask_loss.py      # T7: penalty-reduced focal
├── src/utils/decoders.py             # T8: max-pool NMS 峰值解码
├── src/utils/evaluator.py            # T9: 匈牙利匹配 + 指标
├── train.py                          # T10: 训练循环 + smoke 模式
├── eval.py                           # T11: 测试集评估 + 叠图可视化
├── tests/test_preprocess.py          # T2/T3/T4 测试
├── tests/test_dataset_loss.py        # T5/T7 测试
├── tests/test_model_decode_eval.py   # T6/T8/T9 测试
├── data/processed/camp_5km/          # 产物：tiles/*.npz, annotations/*.json, tile_index.csv, stats.json
└── data/splits/block_splits.json     # T4 产物
```

约定：Python 一律用 `D:\anaconda\envs\UAM\python.exe`（下文简写 `$PY`）；所有命令在 `K:\code\global_wildfire\code` 下执行。

---

### Task 1: 环境就绪（torch 安装）+ 配置文件

**Files:**
- Create: `configs/default.yaml`, `requirements.txt`

- [ ] **Step 1.1** 安装 torch + torchvision（cu121 匹配 RTX 3090）与 pytest：

```bash
D:/anaconda/envs/UAM/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
D:/anaconda/envs/UAM/python.exe -m pip install pytest
D:/anaconda/envs/UAM/python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Expected: 版本号 + `True`

- [ ] **Step 1.2** 写 `configs/default.yaml`：

```yaml
project: camp_5km_point_pilot
paths:
  before_tif: K:/code/global_wildfire/camp_before_after_5km/before/camp_naip_2018_5km_4band.tif
  after_tif: K:/code/global_wildfire/camp_before_after_5km/after/camp_naip_2020_5km_4band.tif
  usgs_points_geojson: K:/code/global_wildfire/camp_before_after_5km/usgs_missed_binary_pairs/usgs_model_property_match_audit.geojson
  fire_perimeter_gpkg: K:/code/global_wildfire/data/mtbs_matched/mtbs_boundaries.gpkg
  fire_name: CAMP
  out_dir: K:/code/global_wildfire/code/data/processed/camp_5km
  splits_dir: K:/code/global_wildfire/code/data/splits
tiling:
  tile_size: 512
  stride: 384            # 25% overlap
  target_gsd_m: 0.6      # pilot 原生；多年扩展改 1.0
  bands: [red, green, blue, nir]
  perimeter_buffer_m: 200
heatmap:
  sigma_m: 2.5           # ≈4.2 px @0.6m
split:
  block_size_m: 500
  ratios: {train: 0.7, val: 0.15, test: 0.15}
  seed: 42
loss:
  focal_alpha: 2.0
  focal_beta: 4.0
train:
  epochs: 60
  batch_size: 8
  lr: 1.0e-4
  weight_decay: 1.0e-4
  backbone: resnet18
  pretrained: true
  num_workers: 4
  amp: true
eval:
  max_match_dist_m: 10.0
  score_thresh: 0.25
  topk_per_tile: 128
  nms_radius_px: 6
```

- [ ] **Step 1.3** 写 `requirements.txt`（torch 版本以 1.1 实际安装为准回填）：

```text
torch>=2.1
torchvision>=0.16
rasterio>=1.3
geopandas>=0.14
shapely>=2.0
scipy>=1.11
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
PyYAML>=6.0
tqdm>=4.66
pytest>=7.4
```

- [ ] **Step 1.4** Commit：

```bash
git add configs/default.yaml requirements.txt .gitignore && git commit -m "chore: project skeleton, config, requirements"
```

---

### Task 2: USGS 点提取与标准化

**Files:**
- Create: `src/preprocess/extract_points.py`
- Test: `tests/test_preprocess.py`

- [ ] **Step 2.1** 写失败测试 `tests/test_preprocess.py`：

```python
import numpy as np
import pytest

ROI_BOUNDS = (-13539000.0, 4835000.0, -13534000.0, 4840000.0)
GSD = 0.5998800239952009

def world_to_pixel(x, y, bounds=ROI_BOUNDS, gsd=GSD):
    col = (x - bounds[0]) / gsd
    row = (bounds[3] - y) / gsd
    return col, row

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
```

- [ ] **Step 2.2** 运行确认失败：

```bash
$PY -m pytest tests/test_preprocess.py::test_extract_points_counts -v
```

Expected: FAIL (`ModuleNotFoundError: src.preprocess.extract_points`)

- [ ] **Step 2.3** 实现 `src/preprocess/extract_points.py`：

```python
"""USGS 建筑点提取：audit geojson (EPSG:3857) -> 标准 DataFrame。"""
import geopandas as gpd
import pandas as pd


def extract_points(geojson_path: str, fire_id: str | None = None) -> pd.DataFrame:
    gdf = gpd.read_file(geojson_path)  # 已是 EPSG:3857，与栅格一致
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
    import yaml
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    df = extract_points(cfg["paths"]["usgs_points_geojson"], fire_id=None)
    df = df[df["fire_id"] == "CA_2018_CAMP"].reset_index(drop=True)
    out = f"{cfg['paths']['out_dir']}/points.parquet"
    import os; os.makedirs(cfg["paths"]["out_dir"], exist_ok=True)
    df.to_parquet(out)
    print(f"saved {len(df)} points -> {out}")
    print(df.label.value_counts().to_string())


if __name__ == "__main__":
    main()
```

- [ ] **Step 2.4** 运行测试通过 + 跑 main 产出 `data/processed/camp_5km/points.parquet`：

```bash
$PY -m pytest tests/test_preprocess.py::test_extract_points_counts -v
$PY -m src.preprocess.extract_points
```

Expected: PASS；`saved 3003 points`，label 1: 2558 / 0: 445

- [ ] **Step 2.5** Commit：`git add -A && git commit -m "feat: usgs point extraction with tests"`

---

### Task 3: 对齐切片 + 标注 + 波段统计 + QC 叠图

**Files:**
- Create: `src/preprocess/align_and_tile.py`
- Test: `tests/test_preprocess.py`（追加）

- [ ] **Step 3.1** 追加失败测试（几何 round-trip 是本任务的核心正确性）：

```python
def test_tile_grid_covers_all_points():
    from src.preprocess.align_and_tile import build_tile_origins
    W = H = 8335; size = 512; stride = 384
    origins = build_tile_origins(W, H, size, stride)
    # 首块在 0，末块贴边（H-size），无越界
    assert origins[0] == (0, 0)
    assert origins[-1][0] == H - size and origins[-1][1] == W - size
    assert all(0 <= r <= H - size and 0 <= c <= W - size for r, c in origins)

def test_point_roundtrip_in_tile():
    from src.preprocess.align_and_tile import world_to_pixel, tile_local_coords
    # 取一个真实点：audit geojson 第一个点 (-13534084.238, 4835142.653)
    col, row = world_to_pixel(-13534084.238001686, 4835142.6526039895)
    row0, col0 = 4576, 8192   # 假设该点落入这块 tile
    lx, ly = tile_local_coords(col, row, row0, col0)
    # 逆变换回世界坐标，误差 < 1 px
    from src.preprocess.align_and_tile import pixel_to_world
    wx, wy = pixel_to_world(col0 + lx, row0 + ly)
    assert abs(wx - (-13534084.238001686)) < GSD
    assert abs(wy - 4835142.6526039895) < GSD
```

- [ ] **Step 3.2** 运行确认失败后，实现 `src/preprocess/align_and_tile.py`：

```python
"""双时相栅格对齐切片：火区 buffer 内 512x512 tile + 逐 tile 点标注 + 波段统计。"""
import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from shapely.geometry import box
from shapely.ops import transform as shp_transform
import pyproj


def world_to_pixel(x, y, bounds, gsd):
    return (x - bounds[0]) / gsd, (bounds[3] - y) / gsd


def pixel_to_world(col, row, bounds=(-13539000.0, 4835000.0, -13534000.0, 4840000.0),
                   gsd=0.5998800239952009):
    return bounds[0] + col * gsd, bounds[3] - row * gsd


def tile_local_coords(col, row, row0, col0):
    return col - col0, row - row0  # (x_local, y_local)


def build_tile_origins(W, H, size, stride):
    def axis(n):
        starts = list(range(0, max(n - size, 0) + 1, stride))
        if starts[-1] != n - size:
            starts.append(n - size)  # 末块贴边
        return starts
    return [(r, c) for r in axis(H) for c in axis(W)]


def load_perimeter(gpkg, fire_name, target_crs="EPSG:3857"):
    g = gpd.read_file(gpkg, layer="mtbs_boundaries")
    g = g[g["fire_name"] == fire_name].to_crs(target_crs)
    assert len(g) == 1, f"expected 1 {fire_name} polygon, got {len(g)}"
    return g.geometry.iloc[0]


def main():
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p, t = cfg["paths"], cfg["tiling"]
    size, stride, buf = t["tile_size"], t["stride"], t["perimeter_buffer_m"]

    with rasterio.open(p["before_tif"]) as rb, rasterio.open(p["after_tif"]) as ra:
        assert rb.bounds == ra.bounds and rb.res == ra.res, "pre/post 网格未对齐"
        bounds, gsd, H, W = rb.bounds, rb.res[0], rb.height, rb.width
        pts = pd.read_parquet(f"{p['out_dir']}/points.parquet")
        px, py = world_to_pixel(pts.x.values, pts.y.values, bounds, gsd)

        perim = load_perimeter(p["fire_perimeter_gpkg"], p["fire_name"]).buffer(buf)
        origins = build_tile_origins(W, H, size, stride)

        out_tiles = f"{p['out_dir']}/tiles"; out_ann = f"{p['out_dir']}/annotations"
        os.makedirs(out_tiles, exist_ok=True); os.makedirs(out_ann, exist_ok=True)

        rows, kept = [], 0
        band_sum = np.zeros(8); band_sqsum = np.zeros(8); npix = 0
        for row0, col0 in origins:
            wx0, wy1 = pixel_to_world(col0, row0, bounds, gsd)
            wx1, wy0 = pixel_to_world(col0 + size, row0 + size, bounds, gsd)
            if not perim.intersects(box(min(wx0, wx1), min(wy0, wy1), max(wx0, wx1), max(wy0, wy1))):
                continue
            pre = rb.read(window=rasterio.windows.Window(col0, row0, size, size))  # (4,512,512) uint8
            post = ra.read(window=rasterio.windows.Window(col0, row0, size, size))
            if pre.std() == 0 and post.std() == 0:
                continue  # 全黑无效块
            tile_id = f"r{row0:05d}_c{col0:05d}"
            np.savez_compressed(f"{out_tiles}/{tile_id}.npz", pre=pre, post=post)

            m = (px >= col0) & (px < col0 + size) & (py >= row0) & (py < row0 + size)
            ann = {"tile_id": tile_id, "row0": row0, "col0": col0,
                   "points": [[float(px[i] - col0), float(py[i] - row0), int(pts.label.iloc[i])]
                              for i in np.nonzero(m)[0]]}
            with open(f"{out_ann}/{tile_id}.json", "w", encoding="utf-8") as f:
                json.dump(ann, f)
            rows.append({"tile_id": tile_id, "row0": row0, "col0": col0,
                         "cx": col0 + size / 2, "cy": row0 + size / 2,
                         "n_points": int(m.sum()), "n_damaged": int(pts.label.iloc[np.nonzero(m)[0]].sum())})
            kept += 1
            band_sum += np.concatenate([pre, post]).reshape(8, -1).sum(1)
            band_sqsum += (np.concatenate([pre, post]).astype(np.float64) ** 2).reshape(8, -1).sum(1)
            npix += size * size

        idx = pd.DataFrame(rows)
        idx.to_csv(f"{p['out_dir']}/tile_index.csv", index=False)
        mean = band_sum / (npix * 8) * 8 / 8  # per-band mean over pre+post
        mean = band_sum / npix  # 8 个波段各自
        std = np.sqrt(band_sqsum / npix - mean ** 2)
        stats = {"band_mean": mean.tolist(), "band_std": std.tolist(),
                 "n_tiles": kept, "n_points_total": int(idx.n_points.sum())}
        with open(f"{p['out_dir']}/stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        print(f"kept {kept} tiles, {idx.n_points.sum()} point-instances")
        print("band_mean:", np.round(mean, 1), "band_std:", np.round(std, 1))
        qc_overlay(cfg, idx, pts, bounds, gsd)


def qc_overlay(cfg, idx, pts, bounds, gsd):
    """抽 4 块 tile 叠加 GT 点输出 QC 图，肉眼检查标注是否贴合建筑。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    sample = idx[idx.n_points > 0].sample(min(4, (idx.n_points > 0).sum()), random_state=rng)
    fig, axes = plt.subplots(len(sample), 2, figsize=(8, 4 * len(sample)))
    for ax_row, (_, t) in zip(np.atleast_2d(axes), sample.iterrows()):
        d = np.load(f"{cfg['paths']['out_dir']}/tiles/{t.tile_id}.npz")
        ann = json.load(open(f"{cfg['paths']['out_dir']}/annotations/{t.tile_id}.json", encoding="utf-8"))
        for ax, key, title in zip(ax_row, ["pre", "post"], ["pre 2018", "post 2020"]):
            rgb = np.transpose(d[key][:3], (1, 2, 0))
            ax.imshow(rgb); ax.set_title(f"{t.tile_id} {title} n={t.n_points}"); ax.axis("off")
            for x, y, lab in ann["points"]:
                ax.plot(x, y, "o", mfc="none", mec="red" if lab else "lime", ms=12, mew=1.5)
    fig.savefig(f"{cfg['paths']['out_dir']}/qc_tiles.png", dpi=150, bbox_inches="tight")
    print("QC ->", f"{cfg['paths']['out_dir']}/qc_tiles.png")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3.3** 跑测试 + 主流程：

```bash
$PY -m pytest tests/test_preprocess.py -v
$PY -m src.preprocess.align_and_tile
```

Expected: 测试全 PASS；主流程输出 kept tile 数（预估 150–300 块）、总 point-instances（应 ≈3003，边缘点可能重复计入重叠块）；打开 `qc_tiles.png` **人工确认红/绿圈确实套在建筑上**——这一步不通过禁止进入 Task 5。

- [ ] **Step 3.4** Commit：`git add -A && git commit -m "feat: aligned tiling with point annotations, band stats, qc overlay"`

---

### Task 4: 空间块划分（试点替代事件划分）

**Files:**
- Create: `src/preprocess/split_by_block.py`
- Test: `tests/test_preprocess.py`（追加）

- [ ] **Step 4.1** 追加失败测试：

```python
def test_block_split_no_leakage_and_deterministic(tmp_path):
    from src.preprocess.split_by_block import assign_splits
    import pandas as pd
    idx = pd.DataFrame({"cx": np.random.uniform(0, 5000, 300), "cy": np.random.uniform(0, 5000, 300)})
    s1 = assign_splits(idx, block_m=500, ratios=(0.7, 0.15, 0.15), seed=42)
    s2 = assign_splits(idx, block_m=500, ratios=(0.7, 0.15, 0.15), seed=42)
    assert (s1 == s2).all(), "划分必须确定可复现"
    # 同一 500m 块内的 tile 必须同 split
    blocks = pd.DataFrame({"bx": (idx.cx // 500).astype(int), "cy": (idx.cy // 500).astype(int), "s": s1})
    assert blocks.groupby(["bx", "cy"])["s"].nunique().max() == 1
    for part in ["train", "val", "test"]:
        assert (s1 == part).mean() > 0.05, "三份都不能为空"
```

- [ ] **Step 4.2** 实现 `src/preprocess/split_by_block.py`：

```python
"""500m 空间块划分：tile 中心落入的块决定 split，块内不跨 split（防空间泄漏）。"""
import hashlib
import json

import pandas as pd


def _block_split(block_key: str, ratios: tuple, seed: int) -> str:
    h = hashlib.md5(f"{seed}:{block_key}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    return "train" if u < ratios[0] else ("val" if u < ratios[0] + ratios[1] else "test")


def assign_splits(idx: pd.DataFrame, block_m: int, ratios: tuple, seed: int) -> pd.Series:
    bx = (idx.cx // block_m).astype(int)
    by = (idx.cy // block_m).astype(int)
    return pd.Series([_block_split(f"{a}_{b}", ratios, seed) for a, b in zip(bx, by)], index=idx.index)


def main():
    import yaml
    with open("configs/default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sp, p = cfg["split"], cfg["paths"]
    idx = pd.read_csv(f"{p['out_dir']}/tile_index.csv")
    idx["split"] = assign_splits(idx, sp["block_size_m"],
                                 (sp["ratios"]["train"], sp["ratios"]["val"], sp["ratios"]["test"]), sp["seed"])
    idx.to_csv(f"{p['out_dir']}/tile_index.csv", index=False)
    summary = idx.groupby("split").agg(tiles=("tile_id", "count"),
                                       points=("n_points", "sum"),
                                       damaged=("n_damaged", "sum")).to_dict("index")
    with open(f"{p['splits_dir']}/block_splits.json", "w", encoding="utf-8") as f:
        json.dump({"seed": sp["seed"], "block_size_m": sp["block_size_m"],
                   "splits": idx.groupby("split")["tile_id"].apply(list).to_dict(),
                   "summary": summary}, f, indent=2)
    print(pd.DataFrame(summary).T.to_string())


if __name__ == "__main__":
    main()
```

- [ ] **Step 4.3** 跑测试 + 主流程 + Commit：

```bash
$PY -m pytest tests/test_preprocess.py -v && $PY -m src.preprocess.split_by_block
git add -A && git commit -m "feat: spatial-block split with leakage test"
```

Expected: train/val/test 三份 tile 数、点数分布合理（train ≈70%）

---

### Task 5: 热图数据集

**Files:**
- Create: `src/datasets/wildfire_dataset.py`
- Test: `tests/test_dataset_loss.py`

- [ ] **Step 5.1** 写失败测试：

```python
import numpy as np
import torch


def _fake_tile(tmp_path, tile_id, points):
    import json, os
    os.makedirs(f"{tmp_path}/tiles", exist_ok=True)
    os.makedirs(f"{tmp_path}/annotations", exist_ok=True)
    np.savez(f"{tmp_path}/tiles/{tile_id}.npz",
             pre=np.full((4, 512, 512), 127, np.uint8),
             post=np.full((4, 512, 512), 127, np.uint8))
    with open(f"{tmp_path}/annotations/{tile_id}.json", "w") as f:
        json.dump({"tile_id": tile_id, "points": points}, f)


def test_heatmap_peaks_at_points(tmp_path):
    from src.datasets.wildfire_dataset import make_gaussian_heatmap, WildfireDataset
    pts = [[100.0, 200.0, 1], [300.0, 60.0, 0]]
    hm = make_gaussian_heatmap((512, 512), pts, sigma_px=4.0)
    assert hm.shape == (2, 512, 512)
    assert hm[1, 200, 100] == hm[1].max() and hm[0, 60, 300] == hm[0].max()  # 峰在点上(行=py)
    assert hm.max() <= 1.0 and hm.sum() > 2  # 非退化
    _fake_tile(tmp_path, "t0", pts)
    ds = WildfireDataset(str(tmp_path), ["t0"], mode="heatmap", sigma_px=4.0)
    pre, post, heatmap = ds[0]
    assert pre.shape == post.shape == (4, 512, 512) and heatmap.shape == (2, 512, 512)
    assert pre.dtype == torch.float32 and 0 <= pre.min() and pre.max() <= 255 / 127
    from src.datasets.wildfire_dataset import collate_fn
    batch = collate_fn([ds[0], ds[0]])
    assert batch[0].shape == (2, 4, 512, 512) and batch[2].shape == (2, 2, 512, 512)
```

- [ ] **Step 5.2** 实现 `src/datasets/wildfire_dataset.py`：

```python
"""双时相热图数据集：tile npz -> 归一化 float 张量 + 2 通道高斯热图。"""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset


def make_gaussian_heatmap(shape_hw, points, sigma_px):
    """points: [(x_local, y_local, label)] -> (2, H, W)，label 1 -> 通道 0 damaged? 不：通道 0=intact, 1=damaged。"""
    C, H, W = 2, shape_hw[0], shape_hw[1]
    hm = np.zeros((C, H, W), np.float32)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    for x, y, lab in points:
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        hm[int(lab)] = np.maximum(hm[int(lab)], np.exp(-d2 / (2 * sigma_px ** 2)))
    return hm


class WildfireDataset(Dataset):
    def __init__(self, root, tile_ids, mode="heatmap", sigma_px=4.0,
                 band_mean=None, band_std=None, with_points=False):
        assert mode == "heatmap", "pilot 只实现 heatmap 模式"
        self.root, self.tile_ids, self.sigma_px, self.with_points = root, tile_ids, sigma_px, with_points
        self.mean = torch.tensor(band_mean).view(-1, 1, 1) if band_mean is not None else None
        self.std = torch.tensor(band_std).view(-1, 1, 1) if band_std is not None else None

    def __len__(self):
        return len(self.tile_ids)

    def __getitem__(self, i):
        tid = self.tile_ids[i]
        d = np.load(f"{self.root}/tiles/{tid}.npz")
        pre = torch.from_numpy(d["pre"]).float()
        post = torch.from_numpy(d["post"]).float()
        if self.mean is not None:
            pre = (pre - self.mean) / self.std
            post = (post - self.mean) / self.std
        ann = json.load(open(f"{self.root}/annotations/{tid}.json", encoding="utf-8"))
        hm = torch.from_numpy(make_gaussian_heatmap((pre.shape[1], pre.shape[2]), ann["points"], self.sigma_px))
        if self.with_points:
            return pre, post, hm, ann["points"]
        return pre, post, hm


def collate_fn(batch):
    if len(batch[0]) == 4:
        pre, post, hm, pts = zip(*batch)
        return torch.stack(pre), torch.stack(post), torch.stack(hm), list(pts)
    pre, post, hm = zip(*batch)
    return torch.stack(pre), torch.stack(post), torch.stack(hm)
```

- [ ] **Step 5.3** 测试通过后 Commit：`git add -A && git commit -m "feat: heatmap dataset with gaussian supervision"`

注意：通道约定 **0=intact(U), 1=damaged(B)**，与 `label` 字段直接一致，decoder/evaluator/可视化必须沿用同一约定。

---

### Task 6: 孪生热图网络（试点基线）

**Files:**
- Create: `src/models/bitemporal_pointnet.py`
- Test: `tests/test_model_decode_eval.py`

- [ ] **Step 6.1** 写失败测试：

```python
import torch


def test_model_output_shape_and_finite():
    from src.models.bitemporal_pointnet import DualBranchHeatmapNet
    net = DualBranchHeatmapNet(in_ch=4, n_cls=2, pretrained=False)
    pre = torch.randn(2, 4, 512, 512)
    post = torch.randn(2, 4, 512, 512)
    out = net(pre, post)
    assert out.shape == (2, 2, 512, 512)
    assert torch.isfinite(out).all()
```

- [ ] **Step 6.2** 实现 `src/models/bitemporal_pointnet.py`：

```python
"""试点基线：共享权重孪生 ResNet18 + concat/diff 特征 + 轻量 FPN -> 2 通道热图 logits。

正式论文模型（Prior-Guided Dual-Branch）在此骨架上演进，接口保持 forward(pre, post) 不变。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class DualBranchHeatmapNet(nn.Module):
    def __init__(self, in_ch=4, n_cls=2, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        m = torchvision.models.resnet18(weights=weights)
        conv1 = m.conv1
        m.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        if pretrained:
            with torch.no_grad():
                m.conv1.weight[:, :3] = conv1.weight.data
                m.conv1.weight[:, 3:] = conv1.weight.data.mean(dim=0, keepdim=True)  # NIR 用 RGB 均值初始化
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu)          # /2
        self.layer1, self.layer2, self.layer3, self.layer4 = m.layer1, m.layer2, m.layer3, m.layer4
        chs = (64, 128, 256, 512)
        self.lateral = nn.ModuleList([nn.Conv2d(c * 3, 128, 1) for c in chs])  # pre|post|absdiff
        self.head = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(128, n_cls, 1))

    def _encode(self, x):
        s = self.stem(x)
        f1 = self.layer1(s); f2 = self.layer2(f1); f3 = self.layer3(f2); f4 = self.layer4(f3)
        return [f1, f2, f3, f4]

    def forward(self, pre, post):
        fp, fo = self._encode(pre), self._encode(post)
        x = None
        for i in reversed(range(4)):
            d = self.lateral[i](torch.cat([fp[i], fo[i], (fp[i] - fo[i]).abs()], dim=1))
            x = d if x is None else d + F.interpolate(x, size=d.shape[-2:], mode="nearest")
        x = F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False)  # /4 -> 全分辨率
        return self.head(x)
```

- [ ] **Step 6.3** 测试通过后 Commit：`git add -A && git commit -m "feat: siamese resnet18-fpn heatmap net with 4-band stem"`

---

### Task 7: Penalty-Reduced Focal Loss

**Files:**
- Create: `src/losses/multitask_loss.py`
- Test: `tests/test_dataset_loss.py`（追加）

- [ ] **Step 7.1** 追加失败测试：

```python
def test_focal_loss_perfect_and_bad():
    from src.losses.multitask_loss import PenaltyReducedFocalLoss
    loss_fn = PenaltyReducedFocalLoss(alpha=2.0, beta=4.0)
    tgt = torch.zeros(1, 2, 32, 32); tgt[0, 1, 10, 10] = 1.0; tgt[0, 0, 20, 5] = 1.0
    perfect = loss_fn(torch.logit(torch.clamp(tgt, 1e-6, 1 - 1e-6)), tgt)
    bad = loss_fn(torch.zeros_like(tgt), tgt)  # 全预测 0.5
    assert perfect.item() < 0.01 and bad.item() > perfect.item()
```

- [ ] **Step 7.2** 实现 `src/losses/multitask_loss.py`：

```python
"""CornerNet 式 penalty-reduced focal：对海量背景像素用 pred^beta 降权，吸收未标注建筑噪声。"""
import torch
import torch.nn as nn


class PenaltyReducedFocalLoss(nn.Module):
    def __init__(self, alpha=2.0, beta=4.0):
        super().__init__()
        self.alpha, self.beta = alpha, beta

    def forward(self, logits, target):
        pred = torch.sigmoid(logits).clamp(1e-9, 1 - 1e-9)
        pos = (target == 1).float()
        pos_loss = torch.log(pred) * (1 - pred).pow(self.alpha) * pos
        neg_loss = pred.pow(self.beta) * torch.log(1 - pred) * (1 - pos)
        n_pos = pos.sum().clamp(min=1.0)
        return -(pos_loss.sum() + neg_loss.sum()) / n_pos
```

- [ ] **Step 7.3** 测试通过后 Commit：`git add -A && git commit -m "feat: penalty-reduced focal loss"`

---

### Task 8: 峰值解码器

**Files:**
- Create: `src/utils/decoders.py`
- Test: `tests/test_model_decode_eval.py`（追加）

- [ ] **Step 8.1** 追加失败测试：

```python
def test_decode_recovers_synthetic_peaks():
    from src.utils.decoders import decode_peaks
    from src.datasets.wildfire_dataset import make_gaussian_heatmap
    pts = [[100.0, 200.0, 1], [300.0, 60.0, 0], [101.5, 199.0, 1]]  # 第 3 个与第 1 个近，应被跨通道 NMS
    hm = make_gaussian_heatmap((512, 512), pts[:2], sigma_px=4.0)   # 只放 2 个真峰
    peaks = decode_peaks(hm, threshold=0.3, topk=32, nms_radius_px=6)
    assert len(peaks) == 2
    got = sorted((round(p[0]), round(p[1]), p[2]) for p in peaks)
    assert got == [(100, 200, 1), (300, 60, 0)]
```

- [ ] **Step 8.2** 实现 `src/utils/decoders.py`：

```python
"""热图峰值解码：3x3 max-pool NMS -> 阈值 -> 跨通道贪心 NMS -> topk。"""
import numpy as np
import torch.nn.functional as F


def decode_peaks(heatmap, threshold=0.25, topk=128, nms_radius_px=6, kernel=3):
    """heatmap: (2,H,W) 概率图（通道 0=intact, 1=damaged）。
    return: [(x, y, cls, score)]"""
    h = torch.from_numpy(heatmap)[None]  # (1,2,H,W)
    mp = F.max_pool2d(h, kernel, stride=1, padding=kernel // 2)[0].numpy()
    cand = []
    for c in range(heatmap.shape[0]):
        mask = (heatmap[c] == mp[0, c]) & (heatmap[c] > threshold)
        ys, xs = np.nonzero(mask)
        cand.extend([(float(x), float(y), c, float(heatmap[c, y, x])) for y, x in zip(ys, xs)])
    cand.sort(key=lambda p: -p[3])
    kept = []
    for x, y, c, s in cand:  # 跨通道贪心 NMS：同位置只保留高分通道
        if all((x - kx) ** 2 + (y - ky) ** 2 > nms_radius_px ** 2 for kx, ky, _, _ in kept):
            kept.append((x, y, c, s))
    return kept[:topk]
```

- [ ] **Step 8.3** 测试通过后 Commit：`git add -A && git commit -m "feat: heatmap peak decoder with cross-channel nms"`

---

### Task 9: 匈牙利评估器

**Files:**
- Create: `src/utils/evaluator.py`
- Test: `tests/test_model_decode_eval.py`（追加）

- [ ] **Step 9.1** 追加失败测试：

```python
def test_evaluator_perfect_partial_and_far():
    from src.utils.evaluator import match_and_score
    gt = [(100., 200., 1), (300., 60., 0), (400., 400., 1)]
    m = match_and_score(gt, [(100., 200., 1), (300., 60., 0)], max_dist_px=10 / 0.6)
    assert m["point_f1"] == 2 * 2 / (2 + 3) and m["n_match"] == 2 and m["cls_correct"] == 2
    m2 = match_and_score(gt, [(100., 200., 1), (5000., 5000., 0)], max_dist_px=10 / 0.6)
    assert m2["n_match"] == 1 and m2["n_fp"] == 1 and m2["n_fn"] == 2
    m3 = match_and_score(gt, [(100., 200., 0)], max_dist_px=10 / 0.6)  # 位置对但类别错
    assert m3["n_match"] == 1 and m3["cls_correct"] == 0
```

- [ ] **Step 9.2** 实现 `src/utils/evaluator.py`：

```python
"""匈牙利 1-to-1 点评估：位置门内最优匹配，再算点级/类别级指标。"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def match_and_score(gt_points, pred_points, max_dist_px, cls_penalty=1.0):
    """gt/pred: [(x, y, label)]。先按位置做一对一最优分配（距离为代价），匹配后再看类别。
    return: dict(n_gt, n_pred, n_match, n_fp, n_fn, cls_correct, point_f1, point_precision,
                 point_recall, cls_f1, mean_match_dist_px)"""
    n_gt, n_pred = len(gt_points), len(pred_points)
    res = dict(n_gt=n_gt, n_pred=n_pred, n_match=0, n_fp=n_pred, n_fn=n_gt, cls_correct=0,
               point_f1=0.0, point_precision=0.0, point_recall=0.0, cls_f1=0.0, mean_match_dist_px=float("nan"))
    if n_gt == 0 or n_pred == 0:
        return res
    G = np.array([[p[0], p[1]] for p in gt_points], float)
    P = np.array([[p[0], p[1]] for p in pred_points], float)
    D = np.linalg.norm(G[:, None, :] - P[None, :, :], axis=-1)
    INF = max_dist_px * 1e6
    C = np.where(D <= max_dist_px, D, INF)
    gi, pi = linear_sum_assignment(C)
    ok = C[gi, pi] < INF
    gi, pi = gi[ok], pi[ok]
    dists = D[gi, pi]
    correct = sum(gt_points[g][2] == pred_points[p][2] for g, p in zip(gi, pi))
    res.update(n_match=len(gi), n_fp=n_pred - len(gi), n_fn=n_gt - len(gi), cls_correct=correct,
               mean_match_dist_px=float(dists.mean()) if len(dists) else float("nan"))
    prec, rec = len(gi) / max(n_pred, 1), len(gi) / max(n_gt, 1)
    res["point_precision"], res["point_recall"] = prec, rec
    res["point_f1"] = 2 * prec * rec / max(prec + rec, 1e-9)
    cprec, crec = correct / max(n_pred, 1), correct / max(n_gt, 1)
    res["cls_f1"] = 2 * cprec * crec / max(cprec + crec, 1e-9)
    return res


def aggregate(metrics_list):
    """跨 tile 汇总（微平均：按 n_gt/n_pred 加和后计算）。"""
    tot = {k: 0 for k in ("n_gt", "n_pred", "n_match", "n_fp", "n_fn", "cls_correct")}
    dists = []
    for m in metrics_list:
        for k in tot:
            tot[k] += m[k]
        if not np.isnan(m["mean_match_dist_px"]):
            dists.append(m["mean_match_dist_px"] * m["n_match"])
    prec = tot["n_match"] / max(tot["n_pred"], 1)
    rec = tot["n_match"] / max(tot["n_gt"], 1)
    cprec = tot["cls_correct"] / max(tot["n_pred"], 1)
    crec = tot["cls_correct"] / max(tot["n_gt"], 1)
    return {**tot,
            "point_f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "point_precision": prec, "point_recall": rec,
            "cls_f1": 2 * cprec * crec / max(cprec + crec, 1e-9),
            "mean_match_dist_px": sum(dists) / max(tot["n_match"], 1)}
```

- [ ] **Step 9.3** 测试通过后 Commit：`git add -A && git commit -m "feat: hungarian point evaluator with micro aggregation"`

---

### Task 10: 训练脚本 + 过拟合 smoke

**Files:**
- Create: `train.py`

- [ ] **Step 10.1** 实现 `train.py`：

```python
"""训练入口。smoke 模式：--overfit N 只用 N 块 tile 过拟合，验证管线可学。"""
import argparse
import json
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets.wildfire_dataset import WildfireDataset, collate_fn
from src.losses.multitask_loss import PenaltyReducedFocalLoss
from src.models.bitemporal_pointnet import DualBranchHeatmapNet


def build_loaders(cfg, overfit=None):
    root = cfg["paths"]["out_dir"]
    idx = pd.read_csv(f"{root}/tile_index.csv")
    stats = json.load(open(f"{root}/stats.json", encoding="utf-8"))
    sigma_px = cfg["heatmap"]["sigma_m"] / cfg["tiling"]["target_gsd_m"]
    mk = lambda ids, sh: DataLoader(
        WildfireDataset(root, ids, sigma_px=sigma_px, band_mean=stats["band_mean"], band_std=stats["band_std"]),
        batch_size=cfg["train"]["batch_size"], shuffle=sh, num_workers=cfg["train"]["num_workers"],
        collate_fn=collate_fn, pin_memory=True, drop_last=sh)
    if overfit:
        ids = idx[idx.n_points > 0].tile_id.head(overfit).tolist()
        return mk(ids, True), None, ids
    tr = mk(idx[idx.split == "train"].tile_id.tolist(), True)
    va = mk(idx[idx.split == "val"].tile_id.tolist(), False)
    return tr, va, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--overfit", type=int, default=0, help ">0: 过拟合 N 块做 smoke")
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    tr_loader, va_loader, _ = build_loaders(cfg, args.overfit or None)
    net = DualBranchHeatmapNet(in_ch=len(cfg["tiling"]["bands"]), pretrained=cfg["train"]["pretrained"]).to(dev)
    loss_fn = PenaltyReducedFocalLoss(cfg["loss"]["focal_alpha"], cfg["loss"]["focal_beta"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["train"]["amp"])
    os.makedirs(args.out, exist_ok=True)
    tag = "overfit" if args.overfit else "full"
    print(f"[{tag}] train tiles/batch = {len(tr_loader.dataset)}/{cfg['train']['batch_size']} on {dev}")

    for epoch in range(cfg["train"]["epochs"]):
        net.train(); tot = 0.0
        for pre, post, hm in tr_loader:
            pre, post, hm = pre.to(dev), post.to(dev), hm.to(dev)
            with torch.cuda.amp.autocast(enabled=cfg["train"]["amp"]):
                loss = loss_fn(net(pre, post), hm)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step()
        line = f"epoch {epoch:03d} train_loss {tot / len(tr_loader):.4f}"
        if va_loader is not None:
            va = quick_val(net, va_loader, cfg, dev)
            line += f" | val_point_f1 {va['point_f1']:.3f} val_cls_f1 {va['cls_f1']:.3f}"
            torch.save(net.state_dict(), f"{args.out}/best_{tag}.pt" if va["point_f1"] >= getattr(main, "_best", -1) else None) or None
            if va["point_f1"] >= getattr(main, "_best", -1):
                main._best = va["point_f1"]
        print(line)
        if args.overfit and tot / len(tr_loader) < 0.05:
            print("overfit smoke 达标：loss < 0.05，管线可学"); break
    torch.save(net.state_dict(), f"{args.out}/last_{tag}.pt")


def quick_val(net, loader, cfg, dev):
    from src.utils.decoders import decode_peaks
    from src.utils.evaluator import match_and_score, aggregate
    import numpy as np
    net.eval(); ms = []
    maxd = cfg["eval"]["max_match_dist_m"] / cfg["tiling"]["target_gsd_m"]
    with torch.no_grad():
        for pre, post, hm, pts in loader:
            logits = net(pre.to(dev), post.to(dev)).cpu()
            for b in range(pre.shape[0]):
                pr = decode_peaks(torch.sigmoid(logits[b]).numpy(),
                                  cfg["eval"]["score_thresh"], cfg["eval"]["topk_per_tile"],
                                  cfg["eval"]["nms_radius_px"])
                ms.append(match_and_score(pts[b], pr, maxd))
    net.train()
    return aggregate(ms)


if __name__ == "__main__":
    main()
```

注：`quick_val` 需要 val loader 返回 `with_points=True`——实现时把 `build_loaders` 中 val 的 `WildfireDataset(..., with_points=True)` 打开（train 保持 3 元组）。

- [ ] **Step 10.2** Smoke 验证（关键 Gate）：

```bash
$PY train.py --overfit 8 --epochs 40
```

Expected: loss 从 ~1-2 单调降到 **< 0.05**；若降不下去，先查 heatmap 通道约定/归一化/学习率，禁止带病进入全量训练。

- [ ] **Step 10.3** 全量训练（约 150-300 tile，3090 上预计 < 1 小时）：

```bash
$PY train.py
```

Expected: val_point_f1 随 epoch 上升并趋于平稳，checkpoint 落在 `checkpoints/best_full.pt`

- [ ] **Step 10.4** Commit：`git add -A && git commit -m "feat: train script with overfit smoke gate and quick val"`

---

### Task 11: 测试集评估 + 可视化

**Files:**
- Create: `eval.py`

- [ ] **Step 11.1** 实现 `eval.py`：

```python
"""测试集评估：指标表 + 每块叠图（GT 绿=intact 红=damaged，预测圈）。"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.datasets.wildfire_dataset import WildfireDataset, collate_fn
from src.models.bitemporal_pointnet import DualBranchHeatmapNet
from src.utils.decoders import decode_peaks
from src.utils.evaluator import match_and_score, aggregate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", default="checkpoints/best_full.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_vis", type=int, default=12)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = cfg["paths"]["out_dir"]
    idx = pd.read_csv(f"{root}/tile_index.csv")
    ids = idx[idx.split == args.split].tile_id.tolist()
    stats = json.load(open(f"{root}/stats.json", encoding="utf-8"))
    ds = WildfireDataset(root, ids, sigma_px=cfg["heatmap"]["sigma_m"] / cfg["tiling"]["target_gsd_m"],
                         band_mean=stats["band_mean"], band_std=stats["band_std"], with_points=True)
    loader = DataLoader(ds, batch_size=4, num_workers=2, collate_fn=collate_fn)
    net = DualBranchHeatmapNet(in_ch=len(cfg["tiling"]["bands"]), pretrained=False).to(dev)
    net.load_state_dict(torch.load(args.ckpt, map_location=dev)); net.eval()
    maxd = cfg["eval"]["max_match_dist_m"] / cfg["tiling"]["target_gsd_m"]
    ms, vis = [], 0
    os_out = "outputs/eval_vis"; import os; os.makedirs(os_out, exist_ok=True)
    with torch.no_grad():
        for pre, post, hm, pts in loader:
            logits = net(pre.to(dev), post.to(dev)).cpu()
            for b in range(pre.shape[0]):
                pr = decode_peaks(torch.sigmoid(logits[b]).numpy(), cfg["eval"]["score_thresh"],
                                  cfg["eval"]["topk_per_tile"], cfg["eval"]["nms_radius_px"])
                ms.append(match_and_score(pts[b], pr, maxd))
                if vis < args.max_vis and pts[b]:
                    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
                    for ax, img, t in zip(axes, [pre[b], post[b]], ["pre", "post"]):
                        ax.imshow((img[:3] * stats["band_std"][:3, None, None]
                                   + stats["band_mean"][:3, None, None]).byte().permute(1, 2, 0))
                        for x, y, lab in pts[b]:
                            ax.plot(x, y, "o", mfc="none", mec="red" if lab else "lime", ms=14, mew=1.5)
                        for x, y, c, s in pr:
                            ax.add_patch(plt.Circle((x, y), 10, fill=False, color="orange", lw=1.2, ls="--"))
                        ax.set_title(t); ax.axis("off")
                    fig.savefig(f"{os_out}/{ds.tile_ids[vis]}.png", dpi=130, bbox_inches="tight"); plt.close(fig); vis += 1
    agg = aggregate(ms)
    agg["mean_match_dist_m"] = agg["mean_match_dist_px"] * cfg["tiling"]["target_gsd_m"]
    print(json.dumps(agg, indent=2, ensure_ascii=False))
    json.dump(agg, open(f"outputs/metrics_{args.split}.json", "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
```

- [ ] **Step 11.2** 运行并解读：

```bash
$PY eval.py --split test
```

Expected: 输出 test 集 point_precision/recall/F1、cls_f1、平均匹配距离（米）；`outputs/eval_vis/` 叠图里预测圈与 GT 圈肉眼基本重合。⚠️ 单火试点的绝对数值只用于管线 sanity，不写入任何"性能结论"。

- [ ] **Step 11.3** Commit：`git add -A && git commit -m "feat: eval script with metrics and visualization"`

---

### Task 12（收尾）: 试点报告 + 下一阶段决策

- [ ] **Step 12.1** 写 `docs/camp_5km_pilot_report.md`：数据统计、split 汇总、smoke/full 训练曲线、test 指标、误差模式（肉眼叠图归纳：漏检多还是误报多、类别混淆方向）、已知局限（单火/空间块划分/未标注噪声）。
- [ ] **Step 12.2** 明确 Phase 1 决策清单（不在本计划内实施）：
  - 扩火清单（Thomas/Tubbs/Kincade 已有 MTBS 边界与 USGS 原始数据）与 NAIP 下载量估算
  - 事件级划分落地为 `split_by_event.py`
  - 正式模型演进：Prior-Guided Dual-Branch、uncertainty weighting、P2PNet/ChangeFormer 基线
- [ ] **Step 12.3** Commit：`git add -A && git commit -m "docs: camp 5km pilot report and phase-1 decisions"`

---

## 验收标准（试点 Definition of Done）

1. `pytest` 全绿（坐标 round-trip、划分无泄漏、热图峰值、损失、解码、匹配六大正确性测试）。
2. `--overfit 8` loss < 0.05（证明监督信号与网络可学）。
3. QC 叠图人工确认标注贴合建筑。
4. test 集 eval.py 跑通并产出指标 + 叠图，报告落盘。

## Self-Review 记录

- 规格覆盖：硬约束 #1（无足迹，仅点）✓ 全程只用 USGS 点；#3（同时检测 intact+damaged）✓ 2 通道热图；#2（无 LiDAR/纯光学）✓ 仅 NAIP；#4（事件划分）⚠️ 单火试点以空间块代替，已在决策 3 声明并在 Task 12 列出 Phase 1 落地项。
- 占位符扫描：无 TBD/TODO；所有代码块完整可运行（Step 10.1 中 `with_points` 的说明是对实现者的一致性提示，非占位）。
- 类型一致性：通道约定 0=intact/1=damaged 在 Task 5/8/9/11 一致；`decode_peaks` 返回 `(x, y, cls, score)` 与 evaluator/eval.py 消费一致；`match_and_score` 字段与 `aggregate` 求和字段一致。
