import runpy
import sys
from pathlib import Path


# v3 说明：
# - 复用 v2 全部流程与实现，避免代码分叉。
# - 在“不显式传参”时，给一组更 relaxed 的默认值：
#   1) 降低“重叠检测框”带来的过严门控；
#   2) 对暗部目标更包容（框筛选 + 轮廓融合两侧都放宽）。
# - 若命令行显式传入同名参数，则始终以用户传入值为准。
#
# -------------------- 参数位置速查（便于调参） --------------------
# 1) v3 的“参数定义源头”仍在：rtdetrv2_hqsam_infer_v2.py -> main() -> parser.add_argument(...)
# 2) 本文件只做“默认值覆盖”：main() 里 _append_default_if_missing(...)
# 3) 参数生效顺序：
#    - 命令行显式传参 > 本文件 v3 默认 > v2 默认
# 4) 若想看每个参数详细含义，请看 v2 文件顶部和 main() 参数分组注释。
# -------------------------------------------------------------


def _has_arg(argv, name):
    for i, a in enumerate(argv):
        if a == name:
            return True
        if a.startswith(name + "="):
            return True
        # 兼容简写场景（尽管本参数通常是长选项）
        if i + 1 < len(argv) and a in ("-slt",) and name == "--score-low-thr":
            return True
    return False


def _append_default_if_missing(argv, name, value):
    if not _has_arg(argv, name):
        argv.extend([name, str(value)])


def main():
    argv = list(sys.argv)

    # ========== v3 默认覆盖（仅在用户未显式传参时） ==========
    # score-thr：第一道检测框门槛（此处默认对齐当前已验证的 det045 结论）
    # - 作用：保留更多低分但有效的候选框，避免在 Soft-NMS 之前就把召回收益丢掉。
    # soft-nms-score-thr：Soft-NMS 保留阈值（此处调低到 0.08）
    # - 作用：在框相互抑制后，保留更多候选，减少过早丢框。
    _append_default_if_missing(argv, "--score-thr", 0.45)
    _append_default_if_missing(argv, "--soft-nms-score-thr", 0.08)

    # overlap-iou-thr：拥挤重叠风险阈值（此处提高到 0.6）
    # - 作用：减少“风险分支”触发频率，避免过于保守地回退。
    # score-low-thr：低置信分支阈值（此处调到 0.40）
    # - 作用：暗部中等分框不容易被归入低置信保守分支。
    _append_default_if_missing(argv, "--overlap-iou-thr", 0.6)
    _append_default_if_missing(argv, "--score-low-thr", 0.40)

    # trad-overlap-thr-*：传统轮廓与 HQ 掩膜重叠门槛
    # trad-min-len-ratio-*：传统轮廓长度比门槛
    # min-solidity / min-area-ratio：形状质量门槛
    # - 以上参数整体放宽后，暗部和弱纹理区域更容易保留轮廓。
    _append_default_if_missing(argv, "--trad-overlap-thr-low", 0.28)
    _append_default_if_missing(argv, "--trad-overlap-thr-high", 0.6)
    _append_default_if_missing(argv, "--trad-min-len-ratio-low", 0.5)
    _append_default_if_missing(argv, "--trad-min-len-ratio-high", 0.5)
    _append_default_if_missing(argv, "--min-solidity", 0.3)
    _append_default_if_missing(argv, "--min-area-ratio", 0.03)

    # 刀痕消除功能保持“默认关闭”：
    # - 你需要时，直接在 v3 命令里显式传 --remove-blade-marks 即可；
    # - 其余 blade-* 参数会沿用 v2 中已经定义好的默认值，也可手动覆盖。

    sys.argv = argv

    v2_path = Path(__file__).resolve().with_name("rtdetrv2_hqsam_infer_v2.py")
    runpy.run_path(str(v2_path), run_name="__main__")


if __name__ == "__main__":
    main()
