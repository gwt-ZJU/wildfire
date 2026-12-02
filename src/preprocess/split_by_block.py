"""500m 空间块划分：tile 中心落入的块决定 split，块内不跨 split（防空间泄漏）。"""
import hashlib
import json
import os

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
    gsd = 0.5998800239952009  # 与栅格一致；后续任务将从 stats/metadata 读取，此处保持单一来源注释
    idx = pd.read_csv(f"{p['out_dir']}/tile_index.csv")
    # cx/cy 是像素坐标：把米制块大小换算成像素块大小（块单位 = 像素 ÷ (block_m/gsd)）
    block_px = sp["block_size_m"] / gsd
    idx["split"] = assign_splits(idx, block_px,
                                 (sp["ratios"]["train"], sp["ratios"]["val"], sp["ratios"]["test"]), sp["seed"])
    idx.to_csv(f"{p['out_dir']}/tile_index.csv", index=False)
    os.makedirs(p["splits_dir"], exist_ok=True)
    summary = idx.groupby("split").agg(tiles=("tile_id", "count"),
                                       points=("n_points", "sum"),
                                       damaged=("n_damaged", "sum")).to_dict("index")
    with open(f"{p['splits_dir']}/block_splits.json", "w", encoding="utf-8") as f:
        json.dump({"seed": sp["seed"], "block_size_m": sp["block_size_m"],
                   "block_size_px": block_px,
                   "splits": idx.groupby("split")["tile_id"].apply(list).to_dict(),
                   "summary": summary}, f, indent=2)
    print(pd.DataFrame(summary).T.to_string())


if __name__ == "__main__":
    main()
