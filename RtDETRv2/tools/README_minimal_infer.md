# 最小推理落地说明

这个入口的目标只有一个：用尽量少的参数跑通当前仓库里的推理链路。

## 入口文件

- Python 入口：`RtDETRv2/tools/minimal_infer.py`
- PowerShell 入口：`RtDETRv2/tools/run_minimal_infer.ps1`
- 图形界面：`RtDETRv2/tools/infer_gui.py`
- 双击启动器：`RtDETRv2/tools/launch_infer_gui.vbs`

## 不用命令行的用法

直接双击 `RtDETRv2/tools/launch_infer_gui.vbs`，会弹出推理界面。

界面里只需要：

- 选择 `config`
- 选择检测器权重
- 选择图片目录或单张图片
- 选择输出目录
- 如果启用 HQ-SAM，再选择 HQ-SAM 权重
- 如果启用 `Task B` 边界细化，再选择 `Refiner` 权重并按需调整输入尺寸、阈值和 `pad`
- 点击“开始推理”

推理日志会直接显示在窗口里，结果可以通过“打开输出目录”查看。
推理完成后，还可以直接打开自动生成的汇总文件。

## 最小必填参数

- `--config`：RT-DETRv2 配置文件
- `--resume`：RT-DETRv2 检测器权重
- `--image-dir` 或 `--im-file`：输入图像目录或单张图像
- `--save-dir`：输出目录

## 环境提醒

除 `RtDETRv2/requirements.txt` 中的依赖外，当前推理链路还依赖 `segment_anything_hq`。如果缺少该库，入口会直接提示依赖缺失。

## 常用可选参数

- `--use-hq-sam`：启用 HQ-SAM 轮廓提取
- `--hq-sam-checkpoint`：HQ-SAM 权重
- `--boundary-head-ckpt`：边界判别头权重
- `--refiner-ckpt`：Task B ROI 边界细化权重
- `--refiner-input-size`：Refiner 输入 patch 尺寸
- `--refiner-prob-thr`：Refiner mask 二值化阈值
- `--refiner-abs-pad`：Refiner ROI 绝对 padding
- `--refiner-pad-ratio`：Refiner ROI 相对 padding
- `--remove-blade-marks`：启用刀痕处理
- `--skip-existing`：跳过已经生成结果的图片
- `--debug-trace`：输出详细追踪日志

## Python 用法

```powershell
python "D:\zjy\code\RealtimeAI-Inspect\RtDETRv2\tools\minimal_infer.py" `
  --config "D:\path\to\rtdetrv2_fiber.yml" `
  --resume "D:\path\to\best.pth" `
  --image-dir "D:\path\to\images" `
  --save-dir "D:\path\to\outputs" `
  --device "cuda" `
  --use-hq-sam `
  --hq-sam-checkpoint "D:\path\to\hq_sam.pth" `
  --boundary-head-ckpt "D:\path\to\boundary_head_best.pth" `
  --refiner-ckpt "D:\path\to\refiner_best.pth" `
  --refiner-input-size 160 `
  --refiner-prob-thr 0.5 `
  --refiner-abs-pad 24 `
  --refiner-pad-ratio 0.10
```

## PowerShell 用法

```powershell
powershell -ExecutionPolicy Bypass -File "D:\zjy\code\RealtimeAI-Inspect\RtDETRv2\tools\run_minimal_infer.ps1" `
  -Config "D:\path\to\rtdetrv2_fiber.yml" `
  -Resume "D:\path\to\best.pth" `
  -ImageDir "D:\path\to\images" `
  -SaveDir "D:\path\to\outputs" `
  -Device "cuda" `
  -UseHqSam `
  -HqSamCheckpoint "D:\path\to\hq_sam.pth" `
  -BoundaryHeadCkpt "D:\path\to\boundary_head_best.pth" `
  -AdditionalArgs @("--refiner-ckpt","D:\path\to\refiner_best.pth","--refiner-input-size","160","--refiner-prob-thr","0.5","--refiner-abs-pad","24","--refiner-pad-ratio","0.10")
```

## 输出内容

输出目录默认会包含：

- `*_hqsam_contours.jpg`：叠加轮廓的可视化结果
- `*_final_mask.png`：最终 mask
- `runtime_config.json`：本次推理的关键参数记录
- `inference_summary.json`：本次任务的总耗时、平均耗时、成功数与成功率汇总
- `inference_manifest.csv`：逐张图像的输入路径、结果路径、成功状态与 mask 前景像素统计

当启用 `Task B` 边界细化时，`runtime_config.json` 和 `inference_summary.json` 中也会同步记录 `refiner_ckpt` 及其相关参数，便于后续复现实验配置。

如果启用了候选调试或刀痕调试，原始脚本还会继续输出对应的调试文件。
