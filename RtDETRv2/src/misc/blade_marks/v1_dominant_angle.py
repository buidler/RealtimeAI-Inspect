import cv2
import numpy as np


def _trace(emit_trace, trace_enabled, trace_log_path, msg):
    if emit_trace is not None:
        emit_trace(trace_enabled, trace_log_path, msg)


def _normalize_line_angle_deg(x1, y1, x2, y2):
    angle = float(np.degrees(np.arctan2(float(y2) - float(y1), float(x2) - float(x1))))
    return angle % 180.0


def _collect_line_stats(
    image_np,
    canny_low,
    canny_high,
    line_min_len,
    line_max_gap,
    angle_bin_deg,
):
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    edges = cv2.Canny(gray, int(canny_low), int(canny_high))
    hough_thr = max(20, min(120, int(line_min_len * 0.5)))
    raw_lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=hough_thr,
        minLineLength=max(1, int(line_min_len)),
        maxLineGap=max(0, int(line_max_gap)),
    )
    mask = np.zeros(gray.shape, dtype=np.uint8)
    if raw_lines is None or len(raw_lines) == 0:
        return mask, None, None

    bin_count = max(1, int(np.ceil(180.0 / max(1.0, float(angle_bin_deg)))))
    bin_stats = {}
    line_items = []
    for line in raw_lines.reshape(-1, 4):
        x1, y1, x2, y2 = [int(v) for v in line]
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < float(line_min_len):
            continue
        angle = _normalize_line_angle_deg(x1, y1, x2, y2)
        bin_idx = min(bin_count - 1, int(angle / max(1.0, float(angle_bin_deg))))
        stat = bin_stats.setdefault(bin_idx, {"count": 0, "length_sum": 0.0})
        stat["count"] += 1
        stat["length_sum"] += length
        line_items.append((x1, y1, x2, y2, bin_idx))
    return mask, line_items, bin_stats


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
    # V1: 收紧为“主方向 + 可选相邻方向”，并增加主方向纯度约束。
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
    dominant_min_ratio = max(float(min_bin_ratio), 0.45)
    if dominant_stat["count"] < int(min_lines_per_bin) or dominant_ratio < dominant_min_ratio:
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
    for neighbor in (dominant_bin - 1, dominant_bin + 1):
        if neighbor not in bin_stats:
            continue
        stat = bin_stats[neighbor]
        if stat["count"] >= int(min_lines_per_bin) and stat["length_sum"] >= float(min_bin_ratio) * dominant_len_sum:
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
    _trace(
        emit_trace,
        trace_enabled,
        trace_log_path,
        (
            "blade_marks:mask_done "
            f"dominant_bin={dominant_bin} dominant_ratio={dominant_ratio:.3f} "
            f"kept_bins={sorted(kept_bins)} pixels={kept_count}"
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
