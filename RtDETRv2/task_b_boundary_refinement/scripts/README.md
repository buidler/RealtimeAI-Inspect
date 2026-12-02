# 任务 B 脚本规划

当前 `scripts/` 目录先作为真实边界修正任务的脚本入口预留位置。

后续建议新增的脚本包括：

- `build_refinement_dataset.py`
- `train_refiner.py`
- `infer_refiner.py`
- `visualize_refiner_compare.py`

当前阶段不从 `tools/` 直接复制旧脚本，因为任务 B 还没有现成的完整训练链路，后续应以新增脚本为主。
