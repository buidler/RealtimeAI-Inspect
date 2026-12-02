# 任务 B：真实边界修正

## 任务定位

- 输入：`RGB + HQ mask + trad mask`
- 标签：真实纤维实例 mask
- 输出：refined mask
- 作用：对已选中的候选 ROI 真正做边界重绘与修正

## 当前直接复用的已有资源

- 实例级真实边界标注：
  - `dataset/data/train/labels/`
  - `dataset/data/val/labels/`
  - `dataset/data/annotations/instances_train.json`
  - `dataset/data/annotations/instances_val.json`
- 候选来源：
  - `trad contour`
  - `HQ-SAM contour`
- 现有相关推理逻辑入口：`src/misc/candidate_selection.py`

## 目录约定

- `scripts/`：后续放任务 B 的数据整理、训练、推理与可视化脚本
- `configs/`：后续放任务 B 的模型配置、数据集配置
- `docs/`：后续放任务 B 的数据组织说明、网络结构说明
- `outputs/`：后续放任务 B 的训练权重、对比图、推理输出

## 当前已落地脚本

1. `scripts/build_refinement_dataset.py`
   - 从实例级真实标签和 `trad/HQ-SAM` 候选生成 ROI refinement 数据集
2. `scripts/refiner_model.py`
   - `V1` 轻量级 `U-Net` baseline，`V2` 中等残差画师，`V3` 残差 + 注意力画师，以及对应损失函数
3. `scripts/train_refiner.py`
   - 训练 refined mask 模型，支持 `--model-variant v1|v2|v3`
4. `scripts/infer_refiner.py`
   - 对 ROI 数据集执行推理并输出结果图
5. `scripts/visualize_refiner_compare.py`
   - 汇总多张推理结果，生成对比图

## 当前还未闭环的内容

1. 将 refined mask 模型接回主推理链路
2. 将 refined mask 回贴到整图
3. 从 refined mask 提取最终 contour 并替换当前最终轮廓

## 迁移原则

当前阶段先只做“任务级拆分”，保留现有实例分割标注和主流程不动。

等任务 B 真正开工后，再把新增脚本、配置和输出统一放到本目录下管理。
