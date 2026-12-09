# scripts/sampling/quota.py
import sys, os
import numpy as np
import pandas as pd
from src.sampling.core import wui_group, density_band

def compute_quotas(train, cfg):
    """返回每格配额表: cell, bldg_cond, NA_L2NAME, avail_points, quota。

    注: 瓦片清单未建，avail 用点数代理（1 点 ≥ 1 瓦片）。
    规则: 自然占比 + 每格保底 + 生态区保底 → 预算精确且不超可用。
    """
    t = train.copy()
    t["wui_g"] = t["WUI_CLASS"].map(wui_group)
    t["band"] = t["HUDEN2020"].map(density_band)
    t["cell"] = t["wui_g"] + "|" + t["band"].astype(str) + "|" + t["bldg_cond"]
    cell_floor = cfg["strata"]["per_cell_floor_tiles"]
    reg_floor = cfg["vegetation_regions"]["per_region_floor_tiles"]
    pos_total = int(cfg["budget"]["train_tiles"] * (1 - cfg["budget"]["negative_ratio"]))
    B_budget = int(pos_total * cfg["positive_tiles"]["burned_ratio"])
    U_budget = pos_total - B_budget

    rows = []
    for cond, budget in (("B", B_budget), ("U", U_budget)):
        d = t[t.bldg_cond == cond]
        # 格 = WUI组×密度档×B/U×生态区（生态区是格子的一部分，配额才按区聚合正确）
        cells = (d.groupby(["cell", "NA_L2NAME"]).agg(avail=("lon", "size"))
                  .reset_index().rename(columns={"avail": "avail_points"}))
        cells["quota"] = _allocate(cells["avail_points"].values, budget, cell_floor, reg_floor,
                                   cells["NA_L2NAME"].values)
        cells["bldg_cond"] = cond
        rows.append(cells)
    out = pd.concat(rows, ignore_index=True)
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
            stealable = np.where((~m) & (q > np.minimum(cell_floor, avail)),
                                 q - np.minimum(cell_floor, avail), 0.0)
            if stealable.sum() > 0:
                move = np.minimum((stealable / stealable.sum() * deficit).round(), stealable)
                q -= move                       # 从其他区拿走（仅超出保底的部分）
                room = np.maximum(avail - q, 0)
                room[~m] = 0
                if room.sum() > 0:
                    add = np.minimum((room / room.sum() * move.sum()).round(), room)
                    q += add                   # 按剩余空间补进本区
    return _fix_budget(q, avail, budget)

def _fix_budget(q, avail, budget):
    q = np.minimum(q, avail)
    diff = int(budget - q.sum())
    order = np.argsort(-avail)
    i = 0
    while diff != 0 and i < len(q) * 2:
        j = order[i % len(q)]
        if diff > 0 and q[j] < avail[j]:
            q[j] += 1
            diff -= 1
        elif diff < 0 and q[j] > 0:
            q[j] -= 1
            diff += 1
        i += 1
    return q

if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open(r"K:\code\global_wildfire\configs\sampling.yaml", encoding="utf-8"))
    df = pd.read_parquet(cfg["paths"]["matched_eco_parquet"])
    split = pd.read_csv(os.path.join(cfg["paths"]["splits_dir"], "fire_split.csv"))
    train = df[df.Fire_ID.isin(set(split[split.split == "train"]["Fire_ID"]))]
    q = compute_quotas(train, cfg)
    os.makedirs(cfg["paths"]["splits_dir"], exist_ok=True)
    q.to_csv(os.path.join(cfg["paths"]["splits_dir"], "quota_table.csv"), index=False)
    print("quota done: B=", int(q[q.bldg_cond == "B"].quota.sum()),
          "U=", int(q[q.bldg_cond == "U"].quota.sum()), "cells=", len(q))
