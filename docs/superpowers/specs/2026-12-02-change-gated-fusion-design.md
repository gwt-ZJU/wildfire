# Spec: Change-Gated Asymmetric Fusion（模型创新 ①，预注册）

**日期**: 2026-12-02 ｜ **分支**: feature/aug-reg-overfit-fix ｜ **对照冠军**: 裙边版（val 0.741 / test 0.745——test 数字仅存档，本轮选择只看 val）

## 机制假设（可否证）
疤痕 FP（~800 个）源于模型对「有变化但无建筑」证据过度响应；树冠/弱证据 FN 源于证据主导权固定。
**修复机制**：逐像素、逐 FPN 级预测变化门 g∈[0,1]，两期特征按门加权——变区 post 主导（现状暴露损伤）、不变区 pre 主导（完好建筑的干净外观），差分特征恒在。

## 结构（替换现有 concat+1×1 融合，四层同构）
```python
g = sigmoid(conv1x1_g(cat[fp, fo, |fp−fo|]))          # (B,1,h,w) 变化门
d = (1−g)·conv1x1_pre(fp) + g·conv1x1_post(fo) + conv1x1_diff(|fp−fo|)
```
- 门无监督（任务梯度自学）；**禁止**用 dNDVI 辅助监督（避免把刚否证的特征工程从后门放回来）
- 参数量与冠军版相当（3×C→128 vs 1×3C→128，差 <5%）；fp32 孤岛/损失/头/解码全部不动

## 预注册验收协议（跑之前定死）
1. 同预算公平对比：camp_10km / 80ep / lr 3e-4 / D4+冻结+wd / 同种子
2. **val 验收线：gated 的 best val point_f1 > 0.746**（冠军 0.741 + 0.5pt 噪声余量）
3. **机制否证检查（独立于性能）**：训练后在已知烧毁/未烧 tile 上，门的均值须与 dNDVI 分箱单调相关（门确实是"变化检测器"，而非额外容量）；不相关则即使性能过线也判"容量增益非机制增益"
4. val 过线 → test 报告**一次**；不过线/否证 → revert，结论如实记录

## 测试（TDD）
1. 输出形状与冠军一致 (B,2,H/4,W/4)；门形状 (B,1,h,w)、值域 [0,1]
2. pre==post 时输出良定义（diff=0、pre_l=post_l → 门不影响结果）
3. 参数量偏差 <10%
4. 旧 23 测试全绿（gated 为可选构造参数，默认关闭保兼容）

## 产物
`src/models/change_gated_fusion.py`（或并入 bitemporal_pointnet 的融合开关）+ 测试 + 权重 `best_10km_gated.pt` + 门可视化（机制检查用）
