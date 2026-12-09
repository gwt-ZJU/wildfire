# wildfire — 野火建筑损毁点检测（Bi-temporal Point-based）

基于双时相 NAIP 航空影像的**点级**建筑定位与损毁分类：输入对齐的灾前/灾后影像，直接输出建筑点坐标 `(x, y)` 与二值损毁状态（0 完好 / 1 损毁），无需建筑轮廓、LiDAR 或地方 GIS 数据。

> 论文规格与硬约束见项目 AGENTS.md。本分支（`feature/wui-data-pipeline`）交付**全国数据管线**：USGS 建筑损失点 × SILVIS WUI v4 普查区块匹配、生态区标注、火场级分集与 30k 训练瓦片配额设计。

---

## 仓库结构

```text
configs/
  default.yaml                 # 训练配置（Camp 试点）
  sampling.yaml                # 抽样/分集配置（本分支）
src/
  models/ losses/ datasets/    # 模型、损失、数据集（bitemporal_pointnet 等）
  preprocess/                  # 瓦片化、点提取、块划分
  sampling/                    # 【本分支】core / fire_split / quota / tile_sampler
  utils/                       # 解码器、评估器（匈牙利匹配）
scripts/
  verify_sampling.py           # 【本分支】抽样管线验收断言（0 FAIL 交付）
  viz/                         # 【本分支】火场映射/瓦片栅格/512 样本可视化
data/                          # 数据交付物（见下）
docs/
  specs/                       # 【本分支】两份设计 spec
  plans/                       # 实施计划
tests/                         # 单元测试（含 test_sampling.py）
train.py / eval.py
```

## 数据资产（本分支交付，`data/`）

| 文件 | 大小 | 说明 |
|---|---:|---|
| `data/splits/fire_split.csv` | 6 KB | 253 火场 → train 200 / val 14 / test 39（火场级防泄漏） |
| `data/splits/quota_table.csv` | 11 KB | 219 格（WUI组×密度档×B/U×生态区）30k 瓦片配额 |
| `data/splits/split_report.json` | — | 各集点数/火场数/B率/生态区数 |
| `data/matched/usgs_points_wui_matched_eco.parquet` | 43.5 MB | **932,223 个 USGS 建筑点**（2012–2022，含 WUI 全字段 + 生态区标签） |
| `data/matched/ecoregion_distribution.csv` | — | 生态区 L2 × 州点位分布 |
| `data/geo/fire_perimeters_2012_2022.gpkg` | 38.8 MB | 254 火场边界 + 2.4km 缓冲（EPSG:4326） |
| `data/geo/fire_to_blocks.csv` | 2.6 MB | 火场 ↔ WUI 区块映射（78,728 条） |

**不在仓库内的大文件**（体积超 GitHub 限制，可按 §复现 重新生成）：

| 文件 | 大小 | 来源/位置 |
|---|---:|---|
| WUI v4 CONUS GDB（zip） | 4.0 GiB | `https://geoserver.silvis.forest.wisc.edu/geodata/wui_change_2020_v4/CONUS_WUI_block_1990_2020_change_v4_gcs_na83_GDB.zip`（DOI [10.2737/RDS-2015-0012-4](https://doi.org/10.2737/RDS-2015-0012-4)） |
| WUI 区块子集 gpkg | 249 MB | 由 `build_fire_wui_2012_2022.py` 生成（63,187 区块） |
| USGS 匹配点 gpkg | 369 MB | 由 `build_fire_wui_2012_2022.py` 生成 |
| USGS 原始数据 | ~140 MB | `https://doi.org/10.5066/P1QX6UXD`（点/边界/汇总表） |
| EPA Level III 生态区 | 28 MB | `https://dmap-prod-oms-edc.s3.us-east-1.amazonaws.com/ORD/Ecoregions/us/us_eco_l3.zip` |

## 数据谱系

```
USGS 建筑损失点 (2002–2022, 1.77M 点)
   + USGS 火场边界 (362 场)              筛选 2012–2022 → 254 边界 / 932,223 点
   + SILVIS WUI v4 普查区块 GDB (9.16M 块)
        └─ 空间选取：边界∪2.4km 缓冲 ∩ 区块 → 63,187 区块（原始几何 + 无效标记）
        └─ 点内多边形匹配：contains 99.26%，unmatched 0
   + EPA Omernik 生态区 L1/L2/L3 空间连接 → 13 个 L2 生态区
   → 火场级分集（双目标贪心 + 约束爬山）→ train/val/test
   → 配额引擎（WUI×密度×B/U×生态区 219 格）→ 30k 训练瓦片配额
```

## 复现

环境：Python 3.8（`D:/anaconda/envs/Torch`，pandas/geopandas/pyyaml/GDAL 3.6）。

```bash
# 1. WUI 匹配管线（下载 GDB → 并行裁剪 → 点匹配，约 15 分钟）
python scripts/build_fire_wui_2012_2022.py --re-extract
python scripts/verify_pipeline_outputs.py          # 18/18 PASS

# 2. 生态区连接（~2 分钟，prepared 几何加速）
python scripts/join_ecoregions.py

# 3. 火场分集 + 配额（秒级）
python -m src.sampling.fire_split
python -m src.sampling.quota
python scripts/verify_sampling.py                  # 0 FAIL

# 4. 瓦片抽样（待 NAIP 瓦片清单）
python -m src.sampling.tile_sampler <inventory.csv> <out.gpkg>
```

## 关键结果

- **匹配**：932,223 点全部匹配（contains 99.26% / nearest 0.74% / unmatched 0）；验收 18/18 PASS
- **分集**：train 70.1% / val 14.4% / test 15.5%（±5%）；B 点数占比与目标一致；train 覆盖 13/13 生态区，test 39 火场 / 8 生态区
- **配额**：B=6,375 / U=19,125（30k 训练瓦片 = 25.5k 正 + 4.5k 负）；每格保底 30、每生态区保底 200

## 关键数据陷阱（都是实际踩过并已处理的）

1. **WUI GDB 存在同名 BLK20 的重复行**（几何与属性都可能不同）——去重必须"几何并集 + 属性取 HU2020 较大变体"，先到先得会静默劣化 14.6% 的匹配
2. **GDB 原始几何勿 `make_valid`**：会把无效几何毁成零面积细线；原始几何存储，仅谓词抛异常时兜底修复
3. **OpenFileGDB 驱动忽略属性过滤**（where 全表扫），但空间过滤走索引（0.1s/火场）
4. **`CA_2021_RIVER` 有 2 条边界多边形**（254 features = 253 唯一火场，源数据特征）
5. **火场级分集的 B 率天然波动**——评估必须用宏 F1 / PR-AUC（accuracy 在 99% 下可能 Macro F1 只有 0.58）

## 下一步

- NAIP 瓦片化（`src/preprocess/align_and_tile.py` 多年份扩展）：1m 重采样 → 512×512 瓦片清单（含几何）
- `tile_sampler.py` 按配额表抽样 → 30k 训练瓦片（GPKG + CSV）
- 瓦片加载器按 `tile_id` 联表影像对 + 点标注 → 训练
