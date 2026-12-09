# scripts/verify_sampling.py — spec §7 验收断言（0 FAIL 才算交付）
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

print("=== 1. 分集 ===")
check("无火场跨集", df.groupby("Fire_ID")["split"].nunique().max() == 1)
for s, r in (("train", 0.75), ("val", 0.10), ("test", 0.15)):
    share = (df.split == s).mean()
    check(f"{s} 占比 {share:.3f} ≈ {r} (±5%)", abs(share - r) <= 0.05, f"(got {share:.3f})")
check("train 覆盖 13/13 生态区", df[df.split == "train"].NA_L2NAME.nunique() == 13)
check("test ≥10 火场", df[df.split == "test"].Fire_ID.nunique() >= 10)
check("test ≥8 生态区", df[df.split == "test"].NA_L2NAME.nunique() >= 8)
for s, r in (("train", 0.75), ("val", 0.10), ("test", 0.15)):
    b_share = ((df.split == s) & (df.bldg_cond == "B")).sum() / (df.bldg_cond == "B").sum()
    check(f"{s} B点数占比 {b_share:.3f} ≈ {r} (±5%)", abs(b_share - r) <= 0.05, f"(got {b_share:.3f})")

print("\n=== 2. 配额 ===")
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
print("   区域配额达成:")
print(reg.round(0).to_string())

print("\n=== 3. 瓦片层（待 NAIP 瓦片清单） ===")
print("  [SKIP] 30,000 瓦片整 / B:U=25:75 / 负瓦片15% / 格网去重 —— 待瓦片清单")

report = json.load(open(os.path.join(S, "split_report.json")))
print("\n=== 4. 分集报告 ===")
print(json.dumps(report, indent=2, ensure_ascii=False))

print(f"\n==== {len(fails)} FAIL ====")
sys.exit(1 if fails else 0)
