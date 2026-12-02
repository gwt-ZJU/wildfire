# Spec: Canonical CenterNet Skirt Downweight Fix（定位提升 W1-消融①）

**日期**: 2026-12-02 ｜ **动机**: 528 FN 中 ~53% 为置信度分离不足；根因定位为 focal 负样本项缺失 (1−Y)^β 因子（T7 实现简化），高斯裙边像素被当全额负样本，压平峰形与置信度。

## 改动（唯一变量）
`src/losses/multitask_loss.py::PenaltyReducedFocalLoss.forward` 负样本项：
`pred^β · log(1−pred) · (1−pos)` → `(1−target)^β · pred^β · log(1−pred) · (1−pos)`

- 正样本项、÷n_pos、fp32 孤岛：不动
- 已知保留差异（不在本轮）：正典负项用 p^α 而我们用 p^β（背景负梯度更弱，历史上有益，消融留待后续）
- σ、模型、数据、解码、lr/epochs/种子：全部不动

## 测试（TDD）
1. `test_skirt_not_punished`：单锚点+裙边热图（make_gaussian_heatmap），pred=target（软预测）时新损失显著小于旧式损失（裙边不再被罚）；锚点完美尖峰预测两种损失都 ≈0
2. 旧 15+ 测试全绿（perfect<0.01 断言在新形式下依旧成立）

## 流程
1. 失败测试 → 修复 → 全绿 → commit
2. 备份 `best_full.pt` → `best_10km_v1.pt`
3. 同 config 重训（camp_10km, 80ep, lr 3e-4）
4. test 评估 + 阈值前沿 vs 基线（0.718 / P 0.674 / R 0.767）
5. **验收线**: test point_F1 > 0.718 视为收益确认；若下降 → git revert，结论记为「该假设被消融否证」

## 预期机理
裙边降权 → 峰形可加宽、置信度不再被邻格惩罚压平 → 真峰分数段与疤痕 FP 分离 → 同 precision 下 recall 提升（主看 thr 0.15–0.25 段）。
