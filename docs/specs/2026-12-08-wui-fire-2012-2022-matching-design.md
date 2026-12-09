# 设计文档：2012–2022 火场边界 → WUI 区块裁剪 → USGS 点映射

日期：2026-12-08
状态：已获用户确认（方案 A + 空间选取带 2.4km 缓冲；用户要求并行推进，文档与实现并行进行）

## 1. 目标（第一性原理推导）

为后续 512×512 训练集构建提供「火场 → WUI 环境属性」的逐点标注：

- **为什么要裁剪 WUI**：CONUS WUI GDB 有 915 万普查区块，而训练只用得到火场周边区块。先用火场边界把需要的区块子集取出来（空间选取，保留完整区块与属性），后续逐点匹配只在子集上做——比每次全表查询快几个数量级，且子集本身是可复用的中间资产。
- **为什么要 2.4km 缓冲**：USGS 点含 `Direct`（边界内或 <100m 外）与 `Indirect`（>100m 且 <2.4km 外）两类暴露。选取与「边界 ∪ 2.4km 缓冲」相交的区块才能覆盖全部点。**不切几何**：普查区块的 HUDEN/VEG/WUICLASS 是整块统计值，几何切割会使属性失效。
- **范围 2012–2022**：用户指定（含端点，共 254 个火场）。只读取该时段火场的 USGS 点做映射。

## 2. 输入

| 数据 | 路径 | 说明 |
|---|---|---|
| 火场边界 | `data/usgs_fire_perimeters_raw.zip`（`WF_perims_2002_2022.shp`） | 362 个火场，EPSG:6350，筛选 `Year∈[2012,2022]` → 254 个 |
| USGS 建筑点 | `data/usgs_building_loss_points_raw.zip`（`CONUS_bldg_loss_pts_2002_2022.shp`） | 1,770,939 点，AEA_WGS84，筛 `fire_year∈[2012,2022]` |
| WUI v4 | `us_data/wui_v4/CONUS_WUI_block_1990_2020_change_v4_gcs_na83.gdb` | 9,158,401 普查区块，EPSG:4269，35 字段 |

## 3. 处理流程（方案 A，并行）

1. **边界准备**：筛选 2012–2022 火场 → 在 EPSG:6350（米制）下做 2400m 缓冲 → 转 EPSG:4326 存 gpkg。
2. **并行裁剪 WUI**：254 个火场分片到 6 个 worker 进程（每进程独立打开 GDB）。每个火场：`SetSpatialFilterRect(缓冲多边形 bbox)` 走空间索引查询候选 → 与缓冲多边形做精确相交测试 → 返回完整区块（几何 + 35 字段）。
3. **合并去重**：主进程按 `BLK20` 去重（相邻火场缓冲重叠会重复读到同一区块），输出统一 WUI 子集 gpkg（EPSG:4326），并输出 fire↔BLK20 映射表 CSV。
4. **点映射**：读 USGS 点 shp 一遍，只保留 `fire_year∈[2012,2022]` 的点 → STRtree 点内多边形匹配到子集区块；无命中时用最近区块兜底并标记 `match_method=nearest`。
5. **年代对齐**（派生列，同时保留全部四年代字段）：2012–2015→WUI2010；2016–2022→WUI2020。派生 `WUI_CLASS`/`WUI_FLAG`/`HU_DEN`/`VEG_PC`。

## 4. 输出（新文件夹 `K:\code\global_wildfire\wui_fire_2012_2022\`）

```text
wui_fire_2012_2022/
├── perimeters/
│   └── fire_perimeters_2012_2022.gpkg     # 254 火场边界 + 2.4km 缓冲多边形（两个图层）
├── wui/
│   ├── wui_blocks_2012_2022_subset.gpkg   # 去重后的 WUI 区块子集（全 35 字段，EPSG:4326）
│   └── fire_to_blocks.csv                 # Fire_ID ↔ BLK20 映射表
├── matched/
│   ├── usgs_points_wui_matched.gpkg       # 匹配后的 USGS 点（含 WUI 属性）
│   ├── usgs_points_wui_matched.parquet    # 同上（表格式，便于 pandas 分析）
│   └── wui_match_stats.json               # 匹配率、WUI 类别/年代分布、未匹配清单统计
└── logs/
    └── pipeline.log
```

## 5. 验收标准（verification-before-completion）

- 边界：gpkg 中 254 个边界 features、**253 个唯一 Fire_ID**（源数据特征：`CA_2021_RIVER` 有 2 条边界多边形，41.2 + 11.0 km²），`Year` 范围 2012–2022；此差异已由 `scripts/verify_pipeline_outputs.py` 显式断言；
- WUI 子集：无重复 BLK20；每个区块与至少一个缓冲多边形相交；数量与 fire_to_blocks 一致；
- 匹配：匹配点数 = 2012–2022 USGS 点总数（932,223）；`contains` 匹配率 >99%；`nearest`/未匹配全部可解释并导出；
- 抽检：随机 10 个点用 shapely 复核确实落在其 BLK20 区块内；
- 统计：`WUI_CLASS` 分布（interface/intermix/non-WUI/水）、按年代分布合理。

## 6. 已确认的决策记录

- 裁剪语义：空间选取 + 2.4km 缓冲（不切几何）——用户确认
- 实施方案：方案 A（逐火场空间查询，并行）——用户确认
- 时间范围：2012–2022（含端点）——用户指定
- 并行：254 火场按 worker 分片（multiprocessing，6 进程）
- **GDB 重复行（调试发现）**：源 GDB 的 9,158,401 个特征中存在**同名 BLK20 的重复行**，其几何与属性可能不同（例：`040210022002002` 有两个变体，一个 HU=0 不包含点位、一个 HU=1 包含点位）。处理策略：**同名 BLK20 多变体 → 几何取并集（完整覆盖）+ 属性取 HU2020 较大的变体**；原始几何不修复，仅谓词抛异常时用 make_valid 兜底
- 本项目非 git 仓库，设计文档不执行 commit 步骤
