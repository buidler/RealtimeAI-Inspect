# 任务拆分总览

当前将原有“边界相关任务”从目录层面先拆成两条线：

## 任务 A：刀痕 / 伪边界判别

- 目录：`task_a_blade_judgement/`
- 本质角色：裁判
- 负责内容：
  - 局部边界 patch 判别
  - `pos_frac` 计算
  - 候选轮廓保留 / 回退 / 拒绝

## 任务 B：真实边界修正

- 目录：`task_b_boundary_refinement/`
- 本质角色：画师
- 负责内容：
  - ROI 内真实边界重绘
  - refined mask 生成
  - refined contour 提取

## 当前数据来源对应关系

- 任务 A 主要依赖：
  - `dataset/boundary_patches/`
- 任务 B 主要依赖：
  - `dataset/data/train/labels/`
  - `dataset/data/val/labels/`
  - `dataset/data/annotations/instances_*.json`

## 当前拆分策略

这次只做目录层级的解耦，不移动旧数据、不改旧脚本引用。

这样做的目的有两个：

1. 保住现有可运行链路
2. 给后续新增“画师”分支预留清晰入口
