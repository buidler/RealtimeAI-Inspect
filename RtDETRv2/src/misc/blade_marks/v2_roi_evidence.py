from .v1_1_balanced_dominant import build_blade_mark_mask as build_blade_mark_mask_v1_1
from .v1_dominant_angle import _trace


def build_blade_mark_mask(
    image_np,
    canny_low=60,
    canny_high=160,
    line_min_len=80,
    line_max_gap=12,
    line_thickness=3,
    angle_bin_deg=12.0,
    min_lines_per_bin=3,
    min_bin_ratio=0.35,
    dilate_radius=2,
    trace_enabled=False,
    trace_log_path=None,
    emit_trace=None,
):
    # V2: 复用 V1.1 的 blade mask 构建方式，但该 mask 只作为候选级证据，
    # 不再直接改写整张图像。
    return build_blade_mark_mask_v1_1(
        image_np,
        canny_low=canny_low,
        canny_high=canny_high,
        line_min_len=line_min_len,
        line_max_gap=line_max_gap,
        line_thickness=line_thickness,
        angle_bin_deg=angle_bin_deg,
        min_lines_per_bin=min_lines_per_bin,
        min_bin_ratio=min_bin_ratio,
        dilate_radius=dilate_radius,
        trace_enabled=trace_enabled,
        trace_log_path=trace_log_path,
        emit_trace=emit_trace,
    )


def remove_blade_marks(
    image_np,
    canny_low=60,
    canny_high=160,
    line_min_len=80,
    line_max_gap=12,
    line_thickness=3,
    angle_bin_deg=12.0,
    min_lines_per_bin=3,
    min_bin_ratio=0.35,
    dilate_radius=2,
    inpaint_radius=3,
    trace_enabled=False,
    trace_log_path=None,
    emit_trace=None,
):
    mask = build_blade_mark_mask(
        image_np,
        canny_low=canny_low,
        canny_high=canny_high,
        line_min_len=line_min_len,
        line_max_gap=line_max_gap,
        line_thickness=line_thickness,
        angle_bin_deg=angle_bin_deg,
        min_lines_per_bin=min_lines_per_bin,
        min_bin_ratio=min_bin_ratio,
        dilate_radius=dilate_radius,
        trace_enabled=trace_enabled,
        trace_log_path=trace_log_path,
        emit_trace=emit_trace,
    )
    _trace(
        emit_trace,
        trace_enabled,
        trace_log_path,
        f"blade_marks:evidence_only pixels={int((mask > 0).sum())}",
    )
    return image_np, mask
