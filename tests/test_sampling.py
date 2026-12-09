"""抽样与分集模块测试（真实数据断言，pytest 风格）。"""
import os
import numpy as np
import pandas as pd
import yaml

CFG = yaml.safe_load(open(r"K:\code\global_wildfire\configs\sampling.yaml", encoding="utf-8"))
ECO = pd.read_parquet(CFG["paths"]["matched_eco_parquet"])


def test_core_rules():
    from src.sampling.core import wui_group, density_band, cell_key
    assert wui_group("Med_Dens_Interface") == "Interface"
    assert wui_group("Low_Dens_Intermix") == "Intermix"
    assert wui_group("Uninhabited_Veg") == "无人/水域"
    assert wui_group("High_Dens_NoVeg") == "非WUI居住"
    assert density_band(0) == 0 and density_band(6.18) == 0
    assert density_band(20.0) == 1 and density_band(350.0) == 2 and density_band(1200.0) == 3
    assert cell_key("Interface", 2, "B") == "Interface|2|B"


def test_fire_split_properties():
    from src.sampling.fire_split import split_fires
    df = ECO.copy()
    assign = split_fires(df, (0.75, 0.10, 0.15), seed=CFG["split"]["seed"])
    df["split"] = df["Fire_ID"].map(assign)
    n = len(df)
    assert df.groupby("Fire_ID")["split"].nunique().max() == 1          # 无火场跨集
    for s, r in (("train", 0.75), ("val", 0.10), ("test", 0.15)):
        assert abs((df.split == s).mean() - r) <= 0.05
        b_share = ((df.split == s) & (df.bldg_cond == "B")).sum() / (df.bldg_cond == "B").sum()
        assert abs(b_share - r) <= 0.05                                # B 点占比也接近目标
    assert df[df.split == "train"]["NA_L2NAME"].nunique() == 13        # 训练覆盖全部生态区
    assert df[df.split == "test"]["Fire_ID"].nunique() >= 10           # 测试集多样性
    assert df[df.split == "test"]["NA_L2NAME"].nunique() >= 8


def test_quota_properties():
    from src.sampling.quota import compute_quotas
    split = pd.read_csv(os.path.join(CFG["paths"]["splits_dir"], "fire_split.csv"))
    train = ECO[ECO.Fire_ID.isin(set(split[split.split == "train"]["Fire_ID"]))]
    q = compute_quotas(train, CFG)
    assert q[q.bldg_cond == "B"].quota.sum() == 6375
    assert q[q.bldg_cond == "U"].quota.sum() == 19125
    assert (q.quota <= q.avail_points).all()
    assert (q[q.avail_points >= 30].quota >= 30).all()                 # 每格保底
    reg = q.groupby("NA_L2NAME").agg(q_sum=("quota", "sum"), avail=("avail_points", "sum"))
    assert (reg[reg.avail >= 200].q_sum >= 200).all()                  # 生态区保底
    assert q["NA_L2NAME"].nunique() == 13                              # 区域入格后覆盖 13 区
    real = train.groupby("NA_L2NAME")["lon"].size()
    assert (q.groupby("NA_L2NAME")["avail_points"].sum() == real).all()


def test_tile_sampler_synthetic():
    from shapely.geometry import box
    from src.sampling.tile_sampler import sample_tiles
    inv = pd.DataFrame({
        "tile_id": [f"t{i}" for i in range(12)],
        "fire_id": ["F1"] * 6 + ["F2"] * 6,
        "n_B":      [1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0],
        "n_U":      [0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1],
        "wui_group": ["Interface"] * 12,
        "density_band": [1] * 12,
        "eco_l2":   ["6.2"] * 12,
        "grid_id":  ["g1", "g2", "g3", "g1", "g2", "g3", "g4", "g5", "g4", "g5", "g6", "g7"],
    })
    inv["geometry"] = [box(i, i, i + 0.001, i + 0.001) for i in range(12)]
    quota = pd.DataFrame({
        "cell": ["Interface|1|B", "Interface|1|U"],
        "bldg_cond": ["B", "U"],
        "NA_L2NAME": ["6.2", "6.2"],
        "avail_points": [5, 7],
        "quota": [2, 3],
    })
    sel = sample_tiles(inv, quota, seed=1)
    assert (sel.bldg_cond == "B").sum() == 2
    assert (sel.bldg_cond == "U").sum() == 3
    assert sel[["fire_id", "grid_id"]].duplicated().sum() == 0
    assert (sel[sel.bldg_cond == "U"].n_B == 0).all()
