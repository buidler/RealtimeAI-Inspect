import cv2

from .v1_dominant_angle import _collect_line_stats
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
    max_mask_ratio_pct=6.0,
    trace_enabled=False,
    trace_log_path=None,
    emit_trace=None,
):
    # V1.1: 在 V1 的“主方向 + 邻域方向”基础上适度放松主方向纯度，
    # 同时增加 mask 面积保护，避免重新回到 V0 的大面积修图。
    mask, line_items, bin_stats = _collect_line_stats(
        image_np=image_np,
        canny_low=canny_low,
        canny_high=canny_high,
        line_min_len=line_min_len,
        line_max_gap=line_max_gap,
        angle_bin_deg=angle_bin_deg,
    )
    if line_items is None:
        _trace(emit_trace, trace_enabled, trace_log_path, "blade_marks:no_lines")
        return mask
    if not line_items:
        _trace(emit_trace, trace_enabled, trace_log_path, "blade_marks:no_lines_after_len")
        return mask

    dominant_bin, dominant_stat = max(
        bin_stats.items(),
        key=lambda kv: (kv[1]["length_sum"], kv[1]["count"]),
    )
    dominant_len_sum = float(dominant_stat["length_sum"])
    total_len_sum = float(sum(v["length_sum"] for v in bin_stats.values()))
    dominant_ratio = dominant_len_sum / max(total_len_sum, 1e-6)

    # 比 V1 更宽松一些，让“中等集中度”的刀痕也有机会被保留。
    dominant_min_ratio = max(float(min_bin_ratio) * 0.75, 0.25)
    dominant_min_lines = max(2, int(min_lines_per_bin))
    if dominant_stat["count"] < dominant_min_lines or dominant_ratio < dominant_min_ratio:
        _trace(
            emit_trace,
            trace_enabled,
            trace_log_path,
            (
                "blade_marks:no_dominant_angle_bin "
                f"dominant_bin={dominant_bin} dominant_ratio={dominant_ratio:.3f}"
            ),
        )
        return mask

    kept_bins = {dominant_bin}
    neighbor_min_count = max(2, int(min_lines_per_bin) - 1)
    neighbor_min_ratio = max(0.18, float(min_bin_ratio) * 0.55)
    for neighbor in (dominant_bin - 1, dominant_bin + 1):
        if neighbor not in bin_stats:
            continue
        stat = bin_stats[neighbor]
        if stat["count"] >= neighbor_min_count and stat["length_sum"] >= neighbor_min_ratio * dominant_len_sum:
            kept_bins.add(neighbor)

    for x1, y1, x2, y2, bin_idx in line_items:
        if bin_idx in kept_bins:
            cv2.line(mask, (x1, y1), (x2, y2), 255, thickness=max(1, int(line_thickness)))

    if int(dilate_radius) > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (int(dilate_radius) * 2 + 1, int(dilate_radius) * 2 + 1),
        )
        mask = cv2.dilate(mask, kernel, iterations=1)

    kept_count = int((mask > 0).sum())
    mask_ratio_pct = kept_count * 100.0 / max(mask.shape[0] * mask.shape[1], 1)
    if mask_ratio_pct > float(max_mask_ratio_pct):
        _trace(
            emit_trace,
            trace_enabled,
            trace_log_path,
            (
                "blade_marks:mask_rejected_too_large "
                f"dominant_bin={dominant_bin} dominant_ratio={dominant_ratio:.3f} "
                f"kept_bins={sorted(kept_bins)} pixels={kept_count} "
                f"mask_ratio_pct={mask_ratio_pct:.3f}"
            ),
        )
        return mask * 0

    _trace(
        emit_trace,
        trace_enabled,
        trace_log_path,
        (
            "blade_marks:mask_done "
            f"dominant_bin={dominant_bin} dominant_ratio={dominant_ratio:.3f} "
            f"kept_bins={sorted(kept_bins)} pixels={kept_count} "
            f"mask_ratio_pct={mask_ratio_pct:.3f}"
        ),
    )
    return mask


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
    if int((mask > 0).sum()) == 0:
        return image_np, mask
    bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    repaired = cv2.inpaint(bgr, mask, float(inpaint_radius), cv2.INPAINT_TELEA)
    out = cv2.cvtColor(repaired, cv2.COLOR_BGR2RGB)
    _trace(
        emit_trace,
        trace_enabled,
        trace_log_path,
        f"blade_marks:inpaint_done radius={float(inpaint_radius):.2f} pixels={int((mask > 0).sum())}",
    )
    return out, mask
