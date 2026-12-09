# scripts/sampling/fire_split.py
import numpy as np

def split_fires(df, ratios=(0.75, 0.10, 0.15), seed=7):
    """火场级分集：双目标贪心（点数+B点数占比）+ 约束爬山（测试集区域多样性）。

    硬约束: 同火场不跨集; 单火场生态区锁训练; train 覆盖 13 生态区;
            test ≥10 火场且 ≥8 生态区; 各集点数/B点数占比 ≈ 目标(±5%)。
    """
    names = ("train", "val", "test")
    fids = df.groupby("Fire_ID").agg(n=("lon", "size"),
                                     b=("bldg_cond", lambda s: (s == "B").sum()),
                                     eco=("NA_L2NAME", "first"))
    total_n, total_b = fids["n"].sum(), fids["b"].sum()
    targets_n = {s: r * total_n for s, r in zip(names, ratios)}
    targets_b = {s: r * total_b for s, r in zip(names, ratios)}
    rng = np.random.default_rng(seed)

    locked = {idx[0] for idx in df.groupby("NA_L2NAME")["Fire_ID"].unique() if len(idx) == 1}

    assign = {}
    taken_n = {s: 0.0 for s in names}
    taken_b = {s: 0.0 for s in names}
    for f in locked:
        assign[f] = "train"
        taken_n["train"] += fids.loc[f, "n"]
        taken_b["train"] += fids.loc[f, "b"]
    order = rng.permutation(np.array([f for f in fids.index if f not in locked]))
    for f in order:
        s = min(names, key=lambda s: (taken_n[s] + fids.loc[f, "n"] - targets_n[s]) / total_n
                                    + (taken_b[s] + fids.loc[f, "b"] - targets_b[s]) / total_b)
        assign[f] = s
        taken_n[s] += fids.loc[f, "n"]
        taken_b[s] += fids.loc[f, "b"]
    return _fix_diversity(assign, fids, names, targets_n, targets_b, total_n, total_b, locked)

def _metrics(a, fids, names, targets_n, targets_b, total_n, total_b):
    ns = {s: 0.0 for s in names}
    bs = {s: 0.0 for s in names}
    for f, s in a.items():
        ns[s] += fids.loc[f, "n"]
        bs[s] += fids.loc[f, "b"]
    obj = sum(abs(ns[s] - targets_n[s]) / total_n + abs(bs[s] - targets_b[s]) / total_b for s in names)
    return ns, bs, obj

def _regions_of(a, fids, s):
    return {fids.loc[f, "eco"] for f, v in a.items() if v == s}

def _fix_diversity(assign, fids, names, targets_n, targets_b, total_n, total_b, locked):
    cur = dict(assign)
    all_ecos = set(fids["eco"])

    # Phase 1: 提升 test 生态区数到 ≥8（换入最小火场，不降 train 覆盖）
    for _ in range(20):
        tr = _regions_of(cur, fids, "test")
        if len(tr) >= 8:
            break
        cands_g = [g for g in cur if cur[g] == "train" and g not in locked
                   and fids.loc[g, "eco"] in (all_ecos - tr)
                   and sum(1 for h in cur if cur[h] == "train" and fids.loc[h, "eco"] == fids.loc[g, "eco"]) >= 2]
        if not cands_g:
            break
        g = min(cands_g, key=lambda x: fids.loc[x, "n"])
        test_fires = sorted([f for f in cur if cur[f] == "test" and f not in locked],
                            key=lambda x: fids.loc[x, "n"])
        f_swap = None
        for cand in test_fires:
            trial = {k: v for k, v in cur.items() if k != cand}
            if len(_regions_of(trial, fids, "test")) >= len(tr):   # 移除后不减少区域数
                f_swap = cand
                break
        if f_swap is None:
            break
        cur[g], cur[f_swap] = "test", "train"

    # Phase 2: 约束（test≥10火场/≥8区, train 13区）下爬山优化比例目标
    _, _, best = _metrics(cur, fids, names, targets_n, targets_b, total_n, total_b)
    for _ in range(100):
        improved = False
        pairs = []
        for f in cur:
            if cur[f] != "test" or f in locked:
                continue
            for g in cur:
                if g == f or cur[g] != "train" or g in locked:
                    continue
                pairs.append((f, g))
        for f, g in pairs:
            trial = dict(cur)
            trial[f], trial[g] = "test", "train"
            if len(_regions_of(trial, fids, "test")) < 8:
                continue
            if sum(1 for v in trial.values() if v == "test") < 10:
                continue
            if len(_regions_of(trial, fids, "train")) != 13:
                continue
            _, _, o = _metrics(trial, fids, names, targets_n, targets_b, total_n, total_b)
            if o < best - 1e-9:
                cur, best = trial, o
                improved = True
                break
        if not improved:
            break
    return cur

if __name__ == "__main__":
    import sys, os, json
    import pandas as pd, yaml
    cfg = yaml.safe_load(open(r"K:\code\global_wildfire\configs\sampling.yaml", encoding="utf-8"))
    df = pd.read_parquet(cfg["paths"]["matched_eco_parquet"])
    assign = split_fires(df, (cfg["split"]["train_ratio"], cfg["split"]["val_ratio"], cfg["split"]["test_ratio"]), seed=cfg["split"]["seed"])
    out = df[["Fire_ID"]].drop_duplicates().copy()
    out["split"] = out["Fire_ID"].map(assign)
    os.makedirs(cfg["paths"]["splits_dir"], exist_ok=True)
    out.to_csv(os.path.join(cfg["paths"]["splits_dir"], "fire_split.csv"), index=False)
    df = df.copy()
    df["split"] = df["Fire_ID"].map(assign)
    report = {}
    for s in ("train", "val", "test"):
        d = df[df.split == s]
        report[s] = {"points": int(len(d)), "fires": int(d.Fire_ID.nunique()),
                     "B_rate": round((d.bldg_cond == "B").mean(), 4),
                     "ecoregions": int(d.NA_L2NAME.nunique())}
    json.dump(report, open(os.path.join(cfg["paths"]["splits_dir"], "split_report.json"), "w"), indent=2)
    print("split done:", json.dumps(report, indent=2))
