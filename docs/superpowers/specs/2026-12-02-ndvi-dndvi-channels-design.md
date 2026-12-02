# Spec: NDVI + dNDVI 派生通道（定位提升 W1-③，单变量消融）

**日期**: 2026-12-02 ｜ **基线**: 裙边修复版（test F1 0.745 / P 0.703 / R 0.794）

## 动机
显式提供 NDVI（植被指数）与 dNDVI（火烧强度先验），降低网络学习「比值型特征」的难度；主要目标 = 瓦砾类漏检与疤痕类 FP。已知不解决：未过火树冠下的完好建筑（光学物理极限，已向用户说明）。

## 设计（单变量：输入 4→6 通道）
- **计算位置**：`WildfireDataset.__getitem__`，从**原始 uint8** 计算（归一化前；比值特征不可在标准化后计算）
  - `ndvi = (nir − red)/(nir + red + 1e-6)`，pre/post 各一
  - `dndvi = ndvi_post − ndvi_pre`（共享，两分支都带）
- **通道排布**：pre 分支 `[R,G,B,NIR 归一化×4, ndvi_pre, dndvi/2]`；post 分支 `[R,G,B,NIR 归一化×4, ndvi_post, dndvi/2]`（各 6ch；ndvi∈[−1,1] 天然零居中，dndvi/2 同尺度，不加统计归一化）
- **模型**：`in_ch` 由 train/eval 读 `4 + len(cfg.tiling.derived_channels)` 传入（conv1 的 RGB 复用+均值初始化逻辑对任意 in_ch 已通用）
- **配置**：`tiling.derived_channels: [ndvi, dndvi]`（新键，默认语义：列表空 = 旧行为 4ch）
- **不改**：损失/σ/解码/超参/种子；npz、标注、stats.json 均不重生成

## 测试（TDD）
合成 tile（植被像素 nir=200/red=50；烧毁像素 nir=60/red=60）断言：
1. 输出形状 (6,512,512)×2
2. 通道 4 = ndvi ∈ [−1,1]，植被区 > 0.5，烧毁区 < 0.1
3. 通道 5 = dndvi/2：post 变烧毁的区域为负
4. 旧测试（4ch 路径不受影响——derived_channels 未配置时仍 4ch）

## 流程与验收
备份 `best_full.pt`→`best_10km_skirt.pt` → 重训（camp_10km, 80ep, lr 3e-4）→ test 阈值前沿 vs 0.745。
**验收线: point_F1 > 0.745**；下降则 revert（`derived_channels` 置空即回滚，无需代码回退）。
附带观察：瓦砾类 FN（damaged recall）与疤痕 FP（precision）是否按预期方向动。
