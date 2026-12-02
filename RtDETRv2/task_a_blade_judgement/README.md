# 任务 A：刀痕 / 伪边界判别

## 任务定位

- 输入：局部边界 patch
- 标签：`-1 / 0 / 1`
- 输出：`pos_frac`、可信度、是否回退到 `HQ-SAM`
- 作用：做候选轮廓的保留 / 回退 / 拒绝决策

## 当前直接复用的已有资源

- 数据主目录：`dataset/boundary_patches/`
- 当前训练脚本：`tools/train_boundary_head.py`
- 当前数据生成脚本：
  - `tools/dump_boundary_patches.py`
  - `tools/annotate_boundary_patches.py`
  - `tools/interactive_dump_boundary_patches.py`
  - `tools/interactive_dump_boundary_patches_strong_fusion.py`
- 当前推理决策逻辑：`src/misc/candidate_selection.py`

## 目录约定

- `scripts/`：任务 A 的训练、数据生成、交互标注脚本入口
- `configs/`：后续放任务 A 的训练配置、阈值配置
- `docs/`：后续放任务 A 的说明文档、实验记录
- `outputs/`：后续放任务 A 的训练权重、日志、可视化结果

## 迁移原则

当前阶段先只做“任务级拆分”，不移动旧数据和旧脚本，避免破坏现有可运行流程。

后续若继续整理，可优先把以下内容逐步迁入本目录体系：

1. 任务 A 专属配置文件
2. 任务 A 训练与评估脚本封装
3. 任务 A 输出结果归档
