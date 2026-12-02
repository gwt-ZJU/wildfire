# Ubuntu + 2×RTX 4090 部署与全火场运行指南

## 0. 包内容

```text
wildfire-point-cd/            # 完整仓库（含全部历史/测试/spec/报告）
├── data/raw/                 # 原始输入（随包携带，~624MB）
│   ├── naip/north|south/     #   两个 5km ROI 的 before/after GeoTIFF（camp_10km 可由此重建）
│   ├── mtbs_boundaries.gpkg  #   火边界（含 CAMP）
│   ├── usgs_inside_mtbs.gpkg #   全火场 USGS 点（20,762，Albers 投影）
│   └── usgs_model_property_match_audit.geojson
├── checkpoints/best_10km_champion.pt   # 冠军权重（val 0.741 / test 0.745）
└── scripts/download_full_fire_naip.py # 全火场下载器（断点续传）
```

> 10km 切片数据**不在包内**（全火场管线自建数据集；如需 10km 基线复现：
> `python -m src.preprocess.build_combined --config configs/camp_10km.yaml`，~9 分钟由 data/raw 重建）

## 1. 环境

```bash
conda create -n wildfire python=3.10 -y && conda activate wildfire
pip install -r requirements.txt   # torch 请按本机 CUDA 装（如 cu121）
python -m pytest tests/ -q        # 应全绿（Linux 无需 DLL 自举，env_bootstrap 自动跳过）
```

## 2. 复现当前冠军（可选，验机）

```bash
python train.py --config configs/camp_10km.yaml --lr 3e-4        # ~25-30 min @单卡4090
python eval.py  --config configs/camp_10km.yaml --split test
```

## 3. 全火场（CAMP 621.7 km²，~12,400 块）

```bash
# ① 下载（~7-8GB，断点续传，可分段）
python scripts/download_full_fire_naip.py --from-perimeter-gpkg data/raw/mtbs_boundaries.gpkg \
       --fire-name CAMP --buffer-m 500 --cell-size 5000

# ② 构建（切片+标注+统计+防泄漏划分，~2h CPU）
python -m src.preprocess.build_full_fire --config configs/camp_full.yaml

# ③ 训练（关键：--val-every 4，否则验证吃掉 70% 时长）
python train.py --config configs/camp_full.yaml --lr 3e-4 --val-every 4   # ~2.5-3h @单卡4090

# ④ 评估
python eval.py --config configs/camp_full.yaml --split test
```

## 4. 双 4090 用法（推荐：并行实验而非 DDP）

研究迭代期，两张卡跑**两个不同实验**比 DDP 加速单实验更划算：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config configs/camp_full.yaml --lr 3e-4 --val-every 4 > run_a.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python train.py --config configs/camp_full.yaml --lr 5e-4 --val-every 4 > run_b.log 2>&1 &
```

（DDP 未提供是有意为之；若将来要单实验提速，再加 torchrun 封装。）

## 5. 方法论约定（务必遵守，12-02 裁定）

- 超参不扫参加科学性；改动一律「预注册 spec → val 选择（验收线）→ 机制否证检查 → test 只碰一次」
- 模板见 `docs/superpowers/specs/`，历史战况见 `docs/experiment_log.md`

## 6. 已知坑

- `configs/*.yaml` 路径均为仓库相对路径，**所有命令在仓库根执行**
- 数据下载的 ImageServer 偶发限流：下载器已带重试/续传，中断后重跑同一命令即可
- Windows 版曾在 fp16 下 NaN——loss 已强制 fp32 孤岛，Linux 同样安全
