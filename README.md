# RealtimeAI-Inspect

基于 `RT-DETRv2 + HQ-SAM + 边界判别 + ROI 边界细化` 的工业纤维截面检测与轮廓提取项目。

这个仓库主要服务于课题研究与实验验证，围绕混合纤维横截面图像中的目标检测、候选轮廓比较、刀痕/伪边界抑制以及局部边界重绘，形成一条从实例定位到高精度轮廓输出的完整处理链路。

## 项目概览

当前方法链路可以概括为 5 个连续阶段：

1. 使用 `RT-DETRv2` 进行实例检测，并结合全图检测与局部切图检测提升召回。
2. 使用 `HQ-SAM` 基于检测框生成高质量轮廓候选。
3. 使用边界判别头对候选轮廓局部边界质量进行辅助评估。
4. 使用 `ROI Mask Refinement` 对已保留候选执行局部边界细化。
5. 通过后处理与稳定性保护输出最终轮廓结果。

其中，任务被拆分为两条相互衔接的子线：

- `Task A`：刀痕 / 伪边界判别
- `Task B`：真实边界修正

## 目录结构

```text
RealtimeAI-Inspect/
├─ RtDETRv2/                      # 主体算法与推理/训练代码
│  ├─ configs/                    # 检测模型配置
│  ├─ src/                        # 核心模块实现
│  ├─ tools/                      # 推理、导出、可视化与辅助工具
│  ├─ task_a_blade_judgement/     # Task A：刀痕 / 伪边界判别
│  ├─ task_b_boundary_refinement/ # Task B：ROI 边界细化
│  └─ references/deploy/          # 部署与推理参考脚本
├─ docs/                          # 论文章节、参考文献与插图资源
└─ ultralytics/                   # 相关依赖代码与实验参考
```

## 推荐入口

如果你的目标是先跑通现有推理链路，建议优先使用下面这些入口：

- Python 推理入口：`RtDETRv2/tools/minimal_infer.py`
- PowerShell 启动脚本：`RtDETRv2/tools/run_minimal_infer.ps1`
- 图形界面：`RtDETRv2/tools/infer_gui.py`
- GUI 双击启动器：`RtDETRv2/tools/launch_infer_gui.vbs`

更详细的最小推理说明见：

- `RtDETRv2/tools/README_minimal_infer.md`

## 快速开始

### 1. 安装依赖

先安装 `RtDETRv2/requirements.txt` 中的依赖，并额外确保环境中可用 `segment_anything_hq`。

```powershell
pip install -r "d:\zjy\code\RealtimeAI-Inspect\RtDETRv2\requirements.txt"
```

### 2. 准备必要文件

至少需要准备以下内容：

- `RT-DETRv2` 配置文件
- 检测器权重
- 输入图像目录或单张图像
- 输出目录

如果需要完整边界链路，还需要按需准备：

- `HQ-SAM` 权重
- 边界判别头权重
- `ROI Refinement` 权重

### 3. 运行最小推理

```powershell
python "d:\zjy\code\RealtimeAI-Inspect\RtDETRv2\tools\minimal_infer.py" `
  --config "D:\path\to\rtdetrv2_fiber.yml" `
  --resume "D:\path\to\best.pth" `
  --image-dir "D:\path\to\images" `
  --save-dir "D:\path\to\outputs" `
  --device "cuda"
```

如果要启用完整边界优化链路，可以继续追加：

- `--use-hq-sam`
- `--hq-sam-checkpoint`
- `--boundary-head-ckpt`
- `--refiner-ckpt`

## 任务拆分说明

### Task A：刀痕 / 伪边界判别

目录：`RtDETRv2/task_a_blade_judgement/`

主要负责：

- 局部边界 patch 判别
- `pos_frac` 统计
- 候选轮廓保留 / 替换 / 回退中的边界证据提供

### Task B：真实边界修正

目录：`RtDETRv2/task_b_boundary_refinement/`

主要负责：

- ROI 级真实边界重绘
- refined mask 预测
- refined contour 提取与回贴

任务拆分总览见：

- `RtDETRv2/task_split_overview.md`

## 相关文档

- `RtDETRv2/README.md`：项目简要说明
- `RtDETRv2/tools/README.md`：工具脚本说明
- `RtDETRv2/tools/README_minimal_infer.md`：最小推理落地说明
- `RtDETRv2/task_a_blade_judgement/README.md`：Task A 说明
- `RtDETRv2/task_b_boundary_refinement/README.md`：Task B 说明
- `docs/`：论文章节、方法描述、参考文献与插图素材

## 输出结果

推理输出目录通常会包含以下内容：

- `*_hqsam_contours.jpg`：轮廓叠加可视化
- `*_final_mask.png`：最终 mask
- `runtime_config.json`：本次运行关键参数
- `inference_summary.json`：任务耗时与统计汇总
- `inference_manifest.csv`：逐图像结果清单

## 说明

- 本仓库以研究和实验代码为主，目录内可能包含调试脚本、阶段性实验文件和论文相关材料。
- 模型权重、数据集和大体积实验产物通常不建议直接纳入版本控制。
- 如果你的目标是部署或轻量化改造，建议基于 `minimal_infer.py` 与 `references/deploy/` 进一步整理独立部署仓库。
