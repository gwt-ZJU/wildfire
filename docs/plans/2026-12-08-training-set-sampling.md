# 30k 训练瓦片抽样与火场级分集 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> 本项目非 git 仓库：所有"Commit"步骤跳过（以"运行验证器"替代）。

**Goal:** 实现 configs/sampling.yaml + 火场级分集 + 配额引擎 + 瓦片抽样器，产出 train/val/test 划分与配额表，并通过验收验证器。

**Architecture:** 三个独立 CLI 模块（fire_split → quota → tile_sampler）构成数据流水线，核心规则抽到 core.py；每步产物落盘到 `wui_fire_2012_2022/splits/`；验收标准由 `verify_sampling.py` 统一断言。瓦片抽样器用合成瓦片清单做 TDD，真实运行待 NAIP 切瓦片阶段。

**Tech Stack:** Python 3.8（D:/anaconda/envs/Torch/python.exe，含 pandas/geopandas/pyyaml），纯 assert 测试脚本（无 pytest）。

**Spec:** docs/superpowers/specs/2026-12-08-training-set-sampling-design.md

---

## 文件结构

```
configs/sampling.yaml                       # 全部 7+ 旋钮
scripts/sampling/
  __init__.py
  core.py            # wui_group / density_band / cell_key（配额与抽样共用）
  fire_split.py      # CLI: 生态区内层化火场分集 75/10/15 + 微调
  quota.py           # CLI: 每格配额计算（自然占比 + 每格保底 + 生态区保底）
  tile_sampler.py    # CLI: 按配额从瓦片清单抽样（真实运行待瓦片清单）
scripts/tests/
  test_core.py
  test_fire_split.py
  test_quota.py
  test_tile_sampler.py
scripts/verify_sampling.py                  # spec §7 验收断言
```

---

### Task 1: 配置与核心规则（core.py + configs/sampling.yaml）

**Files:**
- Create: `K:\code\global_wildfire\configs\sampling.yaml`
- Create: `K:\code\global_wildfire\scripts\sampling\__init__.py`（空文件）
- Create: `K:\code\global_wildfire\scripts\sampling\core.py`
- Test: `K:\code\global_wildfire\scripts\tests\test_core.py`

- [ ] **Step 1: 写失败测试**

```python
# scripts/tests/test_core.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sampling.core import wui_group, density_band, cell_key

assert wui_group("Med_Dens_Interface") == "Interface"
assert wui_group("Low_Dens_Intermix") == "Intermix"
assert wui_group("Uninhabited_Veg") == "无人/水域"
assert wui_group("High_Dens_NoVeg") == "非WUI居住"
assert wui_group(None) == "无人/水域"

assert density_band(0) == 0
assert density_band(3.0) == 0
assert density_band(20.0) == 1
assert density_band(350.0) == 2
assert density_band(1200.0) == 3
assert density_band(float("nan")) == 0

assert cell_key("Interface", 2, "B") == "Interface|2|B"
print("test_core OK")
```

- [ ] **Step 2: 运行确认失败**

Run: `"D:/anaconda/envs/Torch/python.exe" -I scripts/tests/test_core.py`
Expected: `ModuleNotFoundError: No module named 'sampling'`

- [ ] **Step 3: 实现 core.py**

```python
# scripts/sampling/core.py
import pandas as pd

DENSITY_BANDS = (6.18, 49.0, 742.0)   # 户/km², WUI 规范阈值

def wui_group(cls):
    """WUI_CLASS -> 4 组。"""
    if pd.isna(cls):
        return "无人/水域"
    if cls in ("Uninhabited_Veg", "Uninhabited_NoVeg", "Water"):
        return "无人/水域"
    if "Interface" in cls:
        return "Interface"
    if "Intermix" in cls:
        return "Intermix"
    return "非WUI居住"

def density_band(huden):
    """HUDEN -> 档位 0..3（≤6.18 / 6.18-49 / 49-742 / >742）；缺失按 0。"""
    if pd.isna(huden) or huden <= 0:
        return 0
    for i, t in enumerate(DENSITY_BANDS, start=1):
        if huden <= t:
            return i - 1
    return len(DENSITY_BANDS) - 1 + 1 if False else 3  # >742 → 3

def cell_key(wui_g, band, cond):
    return f"{wui_g}|{band}|{cond}"
```

注意 `density_band` 最后一行的写法有误，应改为下面的完整版：

```python
def density_band(huden):
    if pd.isna(huden) or huden <= 0:
        return 0
    if huden <= DENSITY_BANDS[0]:
        return 1
    if huden <= DENSITY_BANDS[1]:
        return 2
    return 3
```

（以这段为准；6.18 阈值边界落在档 1，与 WUI 定义一致。）

- [ ] **Step 4: 运行确认通过**

Run: `"D:/anaconda/envs/Torch/python.exe" -I scripts/tests/test_core.py`
Expected: `test_core OK`

- [ ] **Step 5: 写配置文件**

```yaml
# configs/sampling.yaml
split:
  train_ratio: 0.75
  val_ratio: 0.10
  test_ratio: 0.15
  seed: 7
budget:
  train_tiles: 30000
  val_tiles: 3000
  negative_ratio: 0.15
positive_tiles:
  burned_ratio: 0.25
strata:
  per_cell_floor_tiles: 30
vegetation_regions:
  per_region_floor_tiles: 200
spatial:
  grid_cell_max_tiles: 1
paths:
  matched_eco_parquet: K:/code/global_wildfire/wui_fire_2012_2022/matched/usgs_points_wui_matched_eco.parquet
  splits_dir: K:/code/global_wildfire/wui_fire_2012_2022/splits
```

---

### Task 2: 火场级分集（fire_split.py）

**Files:**
- Create: `K:\code\global_wildfire\scripts\sampling\fire_split.py`
- Test: `K:\code\global_wildfire\scripts\tests\test_fire_split.py`

- [ ] **Step 1: 写失败测试**（在真实匹配数据上断言分集性质）

```python
# scripts/tests/test_fire_split.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd, numpy as np, yaml
from sampling.fire_split import split_fires

cfg = yaml.safe_load(open(r"K:\code\global_wildfire\configs\sampling.yaml", encoding="utf-8"))
df = pd.read_parquet(cfg["paths"]["matched_eco_parquet"])
assign = split_fires(df, (0.75, 0.10, 0.15), seed=cfg["split"]["seed"])
df = df.copy(); df["split"] = df["Fire_ID"].map(assign)

# 1) 无火场跨集
assert df.groupby("Fire_ID")["split"].nunique().max() == 1
# 2) 占比 ±5%
n = len(df)
for s, r in (("train", 0.75), ("val", 0.10), ("test", 0.15)):
    share = (df.split == s).sum() / n
    assert abs(share - r) <= 0.05, f"{s} share {share:.3f}"
# 3) 训练覆盖 13/13 生态区
assert df[df.split == "train"]["NA_L2NAME"].nunique() == 13
# 4) 三集都非空
assert set(df.split) == {"train", "val", "test"}
print("test_fire_split OK")
```

- [ ] **Step 2: 运行确认失败**

Run: `"D:/anaconda/envs/Torch/python.exe" -I scripts/tests/test_fire_split.py`
Expected: `ModuleNotFoundError: No module named 'sampling.fire_split'`

- [ ] **Step 3: 实现 fire_split.py**

```python
# scripts/sampling/fire_split.py
import numpy as np

def split_fires(df, ratios=(0.75, 0.10, 0.15), seed=7):
    """生态区内层化火场分集；单火场生态区锁入训练；返回 {Fire_ID: split}。"""
    fids = df.groupby("Fire_ID").size()
    rng = np.random.default_rng(seed)
    assign = {}
    locked = set()   # 单火场生态区 → 锁训练（微调不动它们）
    for eco, idx in df.groupby("NA_L2NAME")["Fire_ID"].unique().items():
        sub = list(idx)
        if len(sub) == 1:
            assign[sub[0]] = "train"
            locked.add(sub[0])
            continue
        order = rng.permutation(np.array(sub))
        cum = np.cumsum(fids.loc[order].values) / fids.loc[sub].sum()
        for f, c in zip(order, cum):
            assign[f] = "train" if c <= ratios[0] else ("val" if c <= ratios[0] + ratios[1] else "test")
    assign = _rebalance(assign, fids, ratios, locked)
    return assign

def _rebalance(assign, fids, ratios, locked, tol=0.03, max_iters=300):
    names = ("train", "val", "test")
    for _ in range(max_iters):
        shares = {}
        for s in names:
            idx = [f for f, v in assign.items() if v == s]
            shares[s] = fids.loc[idx].sum() / fids.sum()
        if all(abs(shares[s] - ratios[i]) <= tol for i, s in enumerate(names)):
            break
        over = max(names, key=lambda s: shares[s] - ratios[names.index(s)])
        under = min(names, key=lambda s: shares[s] - ratios[names.index(s)])
        cands = [f for f, v in assign.items() if v == over and f not in locked]
        if not cands:
            break
        f = min(cands, key=lambda x: fids[x])
        assign[f] = under
    return assign

if __name__ == "__main__":
    import pandas as pd, yaml, json, os
    cfg = yaml.safe_load(open(r"K:\code\global_wildfire\configs\sampling.yaml", encoding="utf-8"))
    df = pd.read_parquet(cfg["paths"]["matched_eco_parquet"])
    assign = split_fires(df, (cfg["split"]["train_ratio"], cfg["split"]["val_ratio"], cfg["split"]["test_ratio"]), seed=cfg["split"]["seed"])
    out = df[["Fire_ID"]].drop_duplicates().copy()
    out["split"] = out["Fire_ID"].map(assign)
    os.makedirs(cfg["paths"]["splits_dir"], exist_ok=True)
    out.to_csv(os.path.join(cfg["paths"]["splits_dir"], "fire_split.csv"), index=False)
    df["split"] = df["Fire_ID"].map(assign)
    report = {}
    for s in ("train", "val", "test"):
        d = df[df.split == s]
        report[s] = {"points": int(len(d)), "fires": int(d.Fire_ID.nunique()),
                     "B_rate": round((d.bldg_cond == "B").mean(), 4),
                     "ecoregions": int(d.NA_L2NAME.nunique())}
    json.dump(report, open(os.path.join(cfg["paths"]["splits_dir"], "split_report.json"), "w"), indent=2)
    print("split done:", json.dumps(report, indent=2))
```

- [ ] **Step 4: 运行测试确认通过**

Run: `"D:/anaconda/envs/Torch/python.exe" -I scripts/tests/test_fire_split.py`
Expected: `test_fire_split OK`

- [ ] **Step 5: 真实运行并产出**

Run: `"D:/anaconda/envs/Torch/python.exe" -I scripts/sampling/fire_split.py`
Expected: 输出 split done + 三集报告；`wui_fire_2012_2022/splits/fire_split.csv` 与 `split_report.json` 生成，占比 ±5%、train 覆盖 13 区。

---

### Task 3: 配额引擎（quota.py）

**Files:**
- Create: `K:\code\global_wildfire\scripts\sampling\quota.py`
- Test: `K:\code\global_wildfire\scripts\tests\test_quota.py`

- [ ] **Step 1: 写失败测试**

```python
# scripts/tests/test_quota.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd, yaml
from sampling.quota import compute_quotas

cfg = yaml.safe_load(open(r"K:\code\global_wildfire\configs\sampling.yaml", encoding="utf-8"))
df = pd.read_parquet(cfg["paths"]["matched_eco_parquet"])
split = pd.read_csv(os.path.join(cfg["paths"]["splits_dir"], "fire_split.csv"))
train_fires = set(split[split.split == "train"]["Fire_ID"])
train = df[df.Fire_ID.isin(train_fires)].copy()

q = compute_quotas(train, cfg)
# 1) B/U 预算精确
assert q[q.bldg_cond == "B"].quota.sum() == 6375
assert q[q.bldg_cond == "U"].quota.sum() == 19125
# 2) 每格保底（可用点数足够时 ≥30）
sat = q[q.avail_points >= 30]
assert (sat.quota >= 30).all()
# 3) 不超可用
assert (q.quota <= q.avail_points).all()
# 4) 生态区保底（区可用 ≥200 时 ≥200）
reg = q.groupby("NA_L2NAME").agg(q_sum=("quota", "sum"), avail=("avail_points", "sum"))
sat_r = reg[reg.avail >= 200]
assert (sat_r.q_sum >= 200).all()
print("test_quota OK")
```

- [ ] **Step 2: 运行确认失败**

Run: `"D:/anaconda/envs/Torch/python.exe" -I scripts/tests/test_quota.py`
Expected: `ModuleNotFoundError: No module named 'sampling.quota'`

- [ ] **Step 3: 实现 quota.py**

```python
# scripts/sampling/quota.py
import numpy as np, pandas as pd
from .core import wui_group, density_band, cell_key

def compute_quotas(train, cfg):
    """返回每格配额表: cell, bldg_cond, NA_L2NAME, avail_points, quota。
    注: 瓦片清单未建，avail 用点数代理（1 点 ≥ 1 瓦片）。"""
    t = train.copy()
    t["wui_g"] = t["WUI_CLASS"].map(wui_group)
    t["band"] = t["HUDEN2020"].map(density_band)
    t["cell"] = t["wui_g"] + "|" + t["band"].astype(str) + "|" + t["bldg_cond"]
    cell_floor = cfg["strata"]["per_cell_floor_tiles"]
    reg_floor = cfg["vegetation_regions"]["per_region_floor_tiles"]
    B_budget = int(cfg["budget"]["train_tiles"] * (1 - cfg["budget"]["negative_ratio"]) * cfg["positive_tiles"]["burned_ratio"])
    U_budget = int(cfg["budget"]["train_tiles"] * (1 - cfg["budget"]["negative_ratio"]) * (1 - cfg["positive_tiles"]["burned_ratio"]))

    rows = []
    for cond, budget in (("B", B_budget), ("U", U_budget)):
        d = t[t.bldg_cond == cond]
        cells = (d.groupby("cell").agg(avail=("lon", "size"), region=("NA_L2NAME", "first"))
                  .reset_index().rename(columns={"avail": "avail_points"}))
        cells["quota"] = _allocate(cells["avail_points"].values, budget, cell_floor, reg_floor,
                                   cells["region"].values)
        cells["bldg_cond"] = cond
        rows.append(cells)
    out = pd.concat(rows, ignore_index=True)
    out = out.rename(columns={"region": "NA_L2NAME"})
    return out[["cell", "bldg_cond", "NA_L2NAME", "avail_points", "quota"]]

def _allocate(avail, budget, cell_floor, reg_floor, regions):
    """自然占比 + 每格保底 + 生态区保底 → 精确预算（不超可用）。"""
    n = len(avail)
    avail = np.asarray(avail, dtype=float)
    q = (avail / avail.sum() * budget).round().astype(int)          # 1) 自然占比
    q = np.maximum(q, np.minimum(cell_floor, avail))                # 2) 每格保底
    floor_comp = np.minimum(cell_floor, avail)
    surplus = np.maximum(q - floor_comp, 0)
    rem = budget - floor_comp.sum()
    if rem > 0 and surplus.sum() > 0:                               # 3) 收回到精确预算
        q = floor_comp + (surplus / surplus.sum() * rem).round().astype(int)
    q = _fix_budget(q, avail, budget)                               # 4) 舍入修正
    for r in pd.unique(regions):                                    # 5) 生态区保底
        m = regions == r
        target = min(reg_floor, avail[m].sum())
        deficit = target - q[m].sum()
        if deficit > 0:
            steal = np.where((~m) & (q > np.minimum(cell_floor, avail)), q - np.minimum(cell_floor, avail), 0)
            if steal.sum() > 0:
                move = np.minimum((steal / steal.sum() * deficit).round().astype(int), steal)
                q[~m] -= move
                q[m] += np.minimum(move.sum(), avail[m].sum() - q[m].sum()).astype(int)
    return _fix_budget(q, avail, budget)

def _fix_budget(q, avail, budget):
    q = np.minimum(q, avail)
    diff = int(budget - q.sum())
    order = np.argsort(-avail)
    i = 0
    while diff != 0 and i < len(q):
        j = order[i % len(q)]
        if diff > 0 and q[j] < avail[j]:
            q[j] += 1; diff -= 1
        elif diff < 0 and q[j] > 0:
            q[j] -= 1; diff += 1
        i += 1
    return q

if __name__ == "__main__":
    import yaml, json, os
    cfg = yaml.safe_load(open(r"K:\code\global_wildfire\configs\sampling.yaml", encoding="utf-8"))
    df = pd.read_parquet(cfg["paths"]["matched_eco_parquet"])
    split = pd.read_csv(os.path.join(cfg["paths"]["splits_dir"], "fire_split.csv"))
    train = df[df.Fire_ID.isin(set(split[split.split == "train"]["Fire_ID"]))]
    q = compute_quotas(train, cfg)
    os.makedirs(cfg["paths"]["splits_dir"], exist_ok=True)
    q.to_csv(os.path.join(cfg["paths"]["splits_dir"], "quota_table.csv"), index=False)
    print("quota done: B=", int(q[q.bldg_cond == "B"].quota.sum()),
          "U=", int(q[q.bldg_cond == "U"].quota.sum()), "cells=", len(q))
```

- [ ] **Step 4: 运行测试确认通过**

Run: `"D:/anaconda/envs/Torch/python.exe" -I scripts/tests/test_quota.py`
Expected: `test_quota OK`

- [ ] **Step 5: 真实运行并产出**

Run: `"D:/anaconda/envs/Torch/python.exe" -I scripts/sampling/quota.py`
Expected: `quota done: B= 6375 U= 19125 cells= …`；`quota_table.csv` 生成。

---

### Task 4: 瓦片抽样器（tile_sampler.py，合成清单 TDD）

**Files:**
- Create: `K:\code\global_wildfire\scripts\sampling\tile_sampler.py`
- Test: `K:\code\global_wildfire\scripts\tests\test_tile_sampler.py`

瓦片清单 CSV 接口（真实清单由 align_and_tile 阶段产出，schema 如下）：

```csv
tile_id,fire_id,n_B,n_U,wui_group,density_band,eco_l2,grid_id
```

- [ ] **Step 1: 写失败测试（合成清单）**

```python
# scripts/tests/test_tile_sampler.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
from sampling.tile_sampler import sample_tiles

inv = pd.DataFrame({
    "tile_id": [f"t{i}" for i in range(12)],
    "fire_id": ["F1"] * 6 + ["F2"] * 6,
    "n_B":      [1,1,1, 0,0,0, 1,1,0, 0,0,0],
    "n_U":      [0,0,0, 1,1,1, 0,0,1, 1,1,1],
    "wui_group":["Interface"] * 12,
    "density_band": [1] * 12,
    "eco_l2":   ["6.2"] * 12,
    "grid_id":  ["g1","g2","g3","g1","g2","g3","g4","g5","g4","g5","g6","g7"],
})
quota = pd.DataFrame({
    "cell": ["Interface|1|B", "Interface|1|U"],
    "bldg_cond": ["B", "U"],
    "NA_L2NAME": ["6.2", "6.2"],
    "avail_points": [5, 7],
    "quota": [2, 3],
})
sel = sample_tiles(inv, quota, seed=1)
# 1) 抽够配额
assert (sel.bldg_cond == "B").sum() == 2
assert (sel.bldg_cond == "U").sum() == 3
# 2) 同 (fire_id, grid_id) 不重复（空间分散）
assert sel[["fire_id", "grid_id"]].duplicated().sum() == 0
# 3) 不抽 U 配额到含 B 的瓦片
assert (sel[sel.bldg_cond == "U"].n_B == 0).all()
print("test_tile_sampler OK")
```

- [ ] **Step 2: 运行确认失败**

Run: `"D:/anaconda/envs/Torch/python.exe" -I scripts/tests/test_tile_sampler.py`
Expected: `ModuleNotFoundError: No module named 'sampling.tile_sampler'`

- [ ] **Step 3: 实现 tile_sampler.py**

```python
# scripts/sampling/tile_sampler.py
import numpy as np, pandas as pd

def sample_tiles(inventory, quota_table, seed=1):
    """按配额表从瓦片清单抽样；B 格取含 B 点的瓦片，U 格取仅 U 点瓦片；
    同 (fire_id, grid_id) 至多 1 瓦片。"""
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
        for _, t in cand.sample(frac=1, random_state=rng.integers(0, 2**31)).iterrows():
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
    import yaml, os
    cfg = yaml.safe_load(open(r"K:\code\global_wildfire\configs\sampling.yaml", encoding="utf-8"))
    inv = pd.read_csv(sys.argv[1])
    quota = pd.read_csv(os.path.join(cfg["paths"]["splits_dir"], "quota_table.csv"))
    sel = sample_tiles(inv, quota)
    sel.to_csv(sys.argv[2], index=False)
    print("sampled tiles:", len(sel))
```

- [ ] **Step 4: 运行测试确认通过**

Run: `"D:/anaconda/envs/Torch/python.exe" -I scripts/tests/test_tile_sampler.py`
Expected: `test_tile_sampler OK`

（真实运行待 NAIP 瓦片清单：`python scripts/sampling/tile_sampler.py <inventory.csv> <out.csv>`）

---

### Task 5: 验收验证器（verify_sampling.py）并跑全量验收

**Files:**
- Create: `K:\code\global_wildfire\scripts\verify_sampling.py`

- [ ] **Step 1: 实现验证器**（断言 spec §7 全部标准）

```python
# scripts/verify_sampling.py
import sys, os, json
import pandas as pd, yaml

cfg = yaml.safe_load(open(r"K:\code\global_wildfire\configs\sampling.yaml", encoding="utf-8"))
S = cfg["paths"]["splits_dir"]
fails = []
def check(name, cond, detail=""):
    print(("  [PASS] " if cond else "  [FAIL] ") + name, detail)
    if not cond:
        fails.append(name)

df = pd.read_parquet(cfg["paths"]["matched_eco_parquet"])
split = pd.read_csv(os.path.join(S, "fire_split.csv"))
df = df.merge(split, on="Fire_ID", how="left")
n = len(df)
check("无火场跨集", df.groupby("Fire_ID")["split"].nunique().max() == 1)
for s, r in (("train", 0.75), ("val", 0.10), ("test", 0.15)):
    share = (df.split == s).mean()
    check(f"{s} 占比 {share:.3f} ≈ {r} (±3%)", abs(share - r) <= 0.03, f"(got {share:.3f})")
check("train 覆盖 13/13 生态区", df[df.split == "train"].NA_L2NAME.nunique() == 13)
train = df[df.split == "train"]
q = pd.read_csv(os.path.join(S, "quota_table.csv"))
B_sum = q[q.bldg_cond == "B"].quota.sum()
U_sum = q[q.bldg_cond == "U"].quota.sum()
check("B 配额 = 6375", B_sum == 6375, f"(got {B_sum})")
check("U 配额 = 19125", U_sum == 19125, f"(got {U_sum})")
check("配额不超可用", (q.quota <= q.avail_points).all())
sat = q[q.avail_points >= 30]
check("每格保底 30（可用≥30）", (sat.quota >= 30).all())
reg = q.groupby("NA_L2NAME").agg(q_sum=("quota", "sum"), avail=("avail_points", "sum"))
sat_r = reg[reg.avail >= 200]
check("生态区保底 200（可用≥200）", (sat_r.q_sum >= 200).all())
report = json.load(open(os.path.join(S, "split_report.json")))
print("\n分集报告:", json.dumps(report, indent=2))
print(f"\n==== {len(fails)} FAIL ====")
sys.exit(1 if fails else 0)
```

- [ ] **Step 2: 运行全量验收**

Run: `"D:/anaconda/envs/Torch/python.exe" -I scripts/verify_sampling.py`
Expected: 全部 `[PASS]`、`==== 0 FAIL ====`。

---

## Self-Review

**Spec 覆盖检查:**
- §3 分集 → Task 2 ✓（生态区内层化、单火场区锁训练、微调 pass、fire_split.csv + 报告）
- §4.1 预算 → Task 3 ✓（B 6375 / U 19125 精确断言）
- §4.2 主轴分层 → Task 1 core + Task 3 ✓（wui_group × density_band × bldg_cond）
- §4.3 生态区保底 → Task 3 ✓（reg_floor 200）
- §4.4 空间卫生 → Task 4 ✓（grid_id 去重）
- §5 验证/测试构成 → Task 2 产出 split 供后续使用；val 3k/test 全量在瓦片阶段执行（计划注明）
- §6 配置 → Task 1 configs/sampling.yaml ✓
- §7 验收 → Task 5 ✓

**占位符扫描:** 无 TBD/TODO；所有代码步骤给出完整代码。density_band 边界语义在 Step 3 注释中定死。

**类型一致性:** `cell_key`（core）与 quota/tile_sampler 中的 `cell` 格式均为 `wui_g|band|cond`；`quota_table.csv` 列名（cell/bldg_cond/NA_L2NAME/avail_points/quota）在 Task 3 产出与 Task 4 消费一致；`split` 取值 train/val/test 全链路一致。
