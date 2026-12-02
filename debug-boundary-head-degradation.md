# Debug Session: boundary-head-degradation
- **Status**: [OPEN]
- **Issue**: 边界判别头从 10 epoch 增加到 20 epoch 后，验证指标退化为 Precision 固定约 0.7301、Recall 恒为 1.0、F1 恒为 0.8440，疑似出现“全判正类”退化。
- **Debug Server**: N/A（当前先基于现有训练日志与 metrics 文件排查）
- **Log File**: N/A（当前证据来自训练输出与 metrics JSON）

## Reproduction Steps
1. 使用 `RtDETRv2/tools/train_boundary_head.py`。
2. 训练集：`RtDETRv2/dataset/boundary_patches/train_v3_dense_10px/patches.csv`。
3. 验证集：`RtDETRv2/dataset/boundary_patches/val_v3_dense_10px/patches.csv`。
4. 运行 20 epoch，输出到 `RtDETRv2/output/boundary_head/boundary_head_v3_e20_best.pth`。
5. 观察 `boundary_head_v3_e20_best_metrics.json` 与训练日志。

## Hypotheses & Verification
| ID | Hypothesis | Likelihood | Effort | Evidence |
|----|------------|------------|--------|----------|
| A | 训练随机性导致模型一开始就掉进“全判正类”坏解 | Medium | Low | 部分确认：脚本未设置随机种子，20 epoch 结果从第 1 个 epoch 起即为全正预测 |
| B | `prob_thr=0.5` 对该次训练不合适，验证口径把大部分样本都判成正类 | Confirmed | Low | 新模型在验证集上的概率最小值约 0.99999988，所有阈值 0.3~0.9 下都全判正 |
| C | `WeightedRandomSampler` 放大了正类倾向，使模型学到偏置分类边界 | Inconclusive | Medium | 训练确实使用加权采样，但仅凭当前证据不能单独证明其是主因 |
| D | 模型输出 logit 整体上移，虽然训练 loss 下降，但验证预测被阈值统一截成正类 | Confirmed | Medium | 新模型对正负样本的 sigmoid 概率几乎全为 1.0，负样本也全部越过阈值 |

## Log Evidence
- 验证集标签分布：正类 1066，负类 394，正类占比 `0.7301369863`。
- 旧模型 `boundary_head_v3_best.pth`：
  - 阈值 0.5 时：`P=0.8319, R=0.6360, F1=0.7209`。
  - 概率分布存在区分度：负样本概率均值约 `0.3538`，正样本概率均值约 `0.6307`。
- 新模型 `boundary_head_v3_e20_best.pth`：
  - 验证集整体概率 `min/mean/max = 0.99999988 / 1.0 / 1.0`。
  - 负样本概率 `min/mean/max = 1.0 / 1.0 / 1.0`。
  - 阈值 0.3~0.9 全部得到同一结果：`P=0.7301, R=1.0000, F1=0.8440`。
- “全判正类”理论 F1：
  - `precision = 1066 / 1460 = 0.7301369863`
  - `recall = 1.0`
  - `F1 = 0.8440221694`
  - 与新模型结果完全一致，说明新模型就是“全正预测”退化解。
- 训练脚本证据：
  - 使用 `WeightedRandomSampler`。
  - 使用固定 `prob_thr=0.5` 直接计算验证集 F1。
  - 未发现 `manual_seed` / `np.random.seed` / `random.seed` 设置。

## Verification Conclusion
- 根因并不是“epoch 增加本身必然导致退化”，而是当前训练与选优口径允许模型掉进“全判正类”的坏解，并把它保存成 best。
- 决定性问题有两个：
  1. **验证集类别分布偏正类**，导致“全判正类”就能得到很高的固定 F1（`0.8440`）。
  2. **best checkpoint 仅按固定阈值 F1 选择**，而这个指标恰好把退化解误判为优解。
- 次要促进因素：
  - 训练脚本未固定随机种子，说明不同运行存在落入不同解的随机性。
  - `WeightedRandomSampler` 可能进一步强化正类倾向，但当前证据不足以单独确认为主因。
