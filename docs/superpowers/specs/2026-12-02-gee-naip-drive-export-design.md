# GEE NAIP 全火场导出到 Google Drive — 设计文档

日期：2026-12-02
状态：待用户审阅
关联：`code/scripts/download_full_fire_naip.py`（既有 ImageServer 下载器）、`code/data/raw/naip_full/cells.json`（90 格网格）、实验日志 W3（全火场数据）

## 1. 背景与目标

训练管线（wildfire-point-cd）目前的全火场 NAIP 获取依赖 CDFW ImageServer 逐子瓦片下载（约 7GB+、限速且需审批排队）。本设计改用 Google Earth Engine 的 `Export.image.toDrive`，将 Camp Fire (2018) 全火场灾前/灾后 NAIP 直接生成于用户的 Google Drive（账户空间充足，~5TB）。

**硬性要求（用户强调）**：导出的 GeoTIFF 的坐标、波段、日期必须可验证无误。

## 2. 决策记录

| 决策点 | 结论 | 依据 |
|---|---|---|
| 空间范围 | MTBS CAMP 边界 + 500m 缓冲 → bbox → 9×10 = 90 格 5km 网格 | 与 `cells.json`、W3 全火场计划一致（用户选定） |
| 分辨率 | 0.5998800239952009 m（原生 0.6m，8335×8335 px/格） | 与现有 camp_naip_{2018,2020}_5km 数据网格逐像素一致（用户选定） |
| 年份 | 仅灾前 2018 + 灾后 2020 一对，共 180 个文件（用户选定） | 直接服务 W3；该区域无 2019 年 NAIP |
| Drive 文件夹 | `camp_full_fire_naip`（用户选定） | 项目命名风格，可扩展到其他火场 |
| 波段 | 4 波段 RGBN，`select(['R','G','B','N'])` | 项目硬性选择（光学含 NIR），GEE 波段序 R,G,B,N |
| CRS | EPSG:3857 | 既有数据约定 |
| dtype | `.toUint8()` 防御性转换 | NAIP 本身为 uint8；防御链路中隐式类型提升，零成本 |
| COG | **不用**（普通 GeoTIFF） | GEE 导出默认已 DEFLATE 无损压缩；COG 金字塔反而 +25–40% 体积 |
| 压缩预期 | 总量约 20–28GB（非 3–6GB） | 既有 5km 文件实测 278MB 原始 → 134MB 压缩 ≈ 2.1×；50GB 原始 × ~2.2⁻¹ |

## 3. 组件

| 文件 | 职责 |
|---|---|
| `code/scripts/export_naip_to_drive.py`（新） | 网格加载与断言、日期预检、构建 mosaic、提交 Drive 导出任务、监控、重试 |
| `code/scripts/verify_naip_drive_export.py`（新） | 下载后逐文件校验坐标/波段/尺寸/日期一致性，出报告 |
| `code/data/raw/naip_full/cells.json`（既有） | 90 格边界的唯一真源（只读） |
| `code/data/raw/mtbs_boundaries.gpkg`（既有） | CAMP 火场边界（只读，用于网格重算断言） |
| 输出：Drive `camp_full_fire_naip/` | 180 个 GeoTIFF |
| 输出：`code/data/raw/naip_full/gee_drive_manifest.json` | 每格源景 ID、实际拍摄日期、timing_class、格边界、期望像素数（日期凭证） |
| 输出：`code/data/raw/naip_full/gee_task_state.json` | 任务提交/状态记录，断点续跑 |

## 4. 导出网格与参数（坐标无误的核心）

1. **网格断言**：脚本从 `mtbs_boundaries.gpkg`（fire_name='CAMP'）重算 边界→EPSG:3857→`union.buffer(500)`→bbox→5km 格网，与 `cells.json` 的 `grid.bbox_3857`、行列数逐项断言一致（误差 ≤1e-6m），不一致即中止。
2. **每格导出参数**（确定性网格三元组，杜绝半像素漂移）：

```python
ee.batch.Export.image.toDrive(
    image=mosaic.select(['R', 'G', 'B', 'N']).toUint8().unmask(0),
    description=f'camp_r{r:02d}_c{c:02d}_{phase}',   # phase ∈ {before_2018, after_2020}
    folder='camp_full_fire_naip',
    fileNamePrefix=f'camp_r{r:02d}_c{c:02d}_{phase}',
    crs='EPSG:3857',
    crsTransform=[gsd, 0, cell_xmin, 0, -gsd, cell_ymax],  # gsd=0.5998800239952009
    dimensions=f'{w_px}x{h_px}',                    # 整格=8335x8335，边缘格按 cells.json 边界换算并断言
    maxPixels=1e10,
)
```

   - 不用 `region`+`scale`（可能引入网格漂移）；`dimensions`+`crsTransform` 完全锁定输出网格。
   - `.unmask(0)`：NAIP 覆盖外填 0，与既有 nodata=0 约定一致，保证 4 波段完整。

## 5. 日期校验（三层）

1. **导出前硬门槛**：对每格×时相，`filterBounds(cell)` 后取源景 `system:id` 与 `system:time_start`；断言灾前所有拍摄日期 < 2018-11-08（ig_date）且灾后所有拍摄日期 > 起火日。任一违规 → 该格中止导出并写入失败清单，绝不静默导出错误时相。已知事实：灾前 2018-07-16~21、灾后 2020-07-08/09，均满足。
   - 时间窗：灾前 `(2017-11-01, 2018-11-08)`，灾后 `(2018-11-08, 2021-01-01)`，以起火日为界（延续既有 timing 哲学：按拍摄日期分类，绝不按年份假设）。
2. **清单留痕**：每格源景 ID、拍摄日期、timing_class/timing_basis='system:time_start' 写入 `gee_drive_manifest.json`（GEE 导出 tif 无法带自定义 tag，日期凭证由清单承担）。
3. **下载后核对**：verify 脚本核对 文件名年份 ↔ 清单日期 ↔ 起火日排序。

## 6. 坐标/波段校验（verify 脚本，逐文件）

对每个下载后的 tif（rasterio）断言：
- CRS == EPSG:3857；波数 == 4；dtype == uint8
- 尺寸 == 清单期望像素数（整格 8335×8335）
- bounds 与 cells.json 格边界误差 ≤ 1e-6 m；GSD == 0.5998800239952009
- 全网格拼接检查：相邻格无缝、无重叠
- 波段序启发式抽检：随机植被像元上 band4(NIR) 均值 > band1(R)，异常标记为 WARN（不判 FAIL）
- 输出 `verification_report.csv` + 汇总（PASS/FAIL/WARN 计数），任一 FAIL 退出码非 0

## 7. 任务管理与容错

- 一次性提交 180 个任务（EE 队列限额内）；`--monitor` 轮询任务状态（READY/RUNNING/COMPLETED/FAILED/CANCELLED），进度打印
- `--retry-failed`：仅重提 FAILED/CANCELLED 的格
- 断点续跑：`gee_task_state.json` 记录每任务 id/状态；重跑时跳过已 COMPLETED
- 预检失败（覆盖缺失/日期违规）与任务失败分开统计，最终汇总报告
- 预估：EE 并发约 20，总耗时约 1.5–3 小时；Drive 端约 20–28GB

## 8. 测试策略（分阶段放行）

1. `--cells r04:c04 --dry-run`：单格干跑，校验网格断言、日期预检、任务参数构造（不提交）
2. 单格真实导出（`--cells r04:c04`）→ Drive 收到文件 → verify 对其校验通过
3. 全量 180 格导出 → verify 全量校验

## 9. 验收标准

- Drive `camp_full_fire_naip/` 含 180 个 GeoTIFF，命名符合 `camp_r*_c*_{before_2018|after_2020}.tif`
- `gee_drive_manifest.json` 覆盖 180/180 格，灾前日期全部 < 2018-11-08 < 灾后日期
- verify 脚本对全部文件 PASS（坐标/尺寸/波数/dtype/GSD），无 FAIL
- 与既有 `camp_naip_2018_5km_4band.tif` 网格兼容性抽查：同范围格的 bounds 与 GSD 一致

## 10. 非目标

- 历史年份序列（2009–2016、2022）导出
- 其他火场（Tubbs/Thomas/Kincade）
- 1.0m 重采样版本
- 从 Drive 自动下载到本地（用户手动下载后跑 verify）
