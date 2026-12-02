import cv2
import numpy as np

from src.misc.infer_trace import emit_trace


def contour_bounds(contour):
    if contour is None or len(contour) < 3:
        return None
    arr = np.asarray(contour, dtype=np.float32)
    x0, y0 = arr.min(axis=0)
    x1, y1 = arr.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def merge_box_with_contour(box, contour, image_shape, pad=6):
    if contour is None or len(contour) < 3:
        return box
    h, w = image_shape[:2]
    bx0, by0, bx1, by1 = [float(v) for v in box]
    cx0, cy0, cx1, cy1 = contour_bounds(contour)
    x0 = max(0.0, min(bx0, cx0) - float(pad))
    y0 = max(0.0, min(by0, cy0) - float(pad))
    x1 = min(float(w), max(bx1, cx1) + float(pad))
    y1 = min(float(h), max(by1, cy1) + float(pad))
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def contour_to_mask_local(contour, bbox, image_shape):
    h, w = image_shape[:2]
    x0, y0, x1, y1 = [int(v) for v in bbox]
    x0 = max(0, min(w - 1, x0))
    x1 = max(0, min(w, x1))
    y0 = max(0, min(h - 1, y0))
    y1 = max(0, min(h, y1))
    if x1 <= x0 or y1 <= y0:
        return None, (x0, y0, x1, y1)
    roi_w = x1 - x0
    roi_h = y1 - y0
    mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    c = np.asarray(contour, dtype=np.float32).copy()
    c[:, 0] -= x0
    c[:, 1] -= y0
    cv2.fillPoly(mask, [c.astype(np.int32)], 255)
    return mask, (x0, y0, x1, y1)


def contour_to_full_mask(contour, image_shape):
    h, w = image_shape[:2]
    if contour is None or len(contour) < 3:
        return np.zeros((h, w), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(contour, dtype=np.int32)], 1)
    return mask


def largest_contour_from_mask(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if cnt.shape[0] < 3:
        return None
    return cnt[:, 0, :].astype(np.float32)


def active_contour_like(points, edge_map, iters=12, alpha=0.2, beta=0.35, search_radius=3):
    pts = np.asarray(points, dtype=np.float32).copy()
    if pts.shape[0] < 6:
        return pts
    h, w = edge_map.shape[:2]
    ys, xs = np.where(edge_map > 0)
    edge_points = np.stack([xs, ys], axis=1).astype(np.float32) if xs.size > 0 else None
    for _ in range(int(iters)):
        prev = np.roll(pts, 1, axis=0)
        nxt = np.roll(pts, -1, axis=0)
        pts = pts + float(alpha) * (prev + nxt - 2.0 * pts)
        if edge_points is not None:
            for i in range(pts.shape[0]):
                px, py = pts[i]
                x0 = max(0, int(px) - int(search_radius))
                x1 = min(w, int(px) + int(search_radius) + 1)
                y0 = max(0, int(py) - int(search_radius))
                y1 = min(h, int(py) + int(search_radius) + 1)
                patch = edge_map[y0:y1, x0:x1]
                if patch.size == 0 or patch.max() == 0:
                    continue
                yy, xx = np.where(patch > 0)
                gx = xx + x0
                gy = yy + y0
                d2 = (gx - px) ** 2 + (gy - py) ** 2
                j = int(np.argmin(d2))
                target = np.array([gx[j], gy[j]], dtype=np.float32)
                pts[i] = pts[i] + float(beta) * (target - pts[i])
        pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    return pts


def refine_contour_post(
    contour,
    box,
    image_np,
    morph_kernel=3,
    close_iter=1,
    open_iter=1,
    smooth_eps=0.002,
    min_keep_area_ratio=0.35,
    trace_enabled=False,
    trace_log_path=None,
):
    emit_trace(trace_enabled, trace_log_path, "post_refine:start")
    mask, bbox = contour_to_mask_local(contour, box, image_np.shape)
    if mask is None:
        emit_trace(trace_enabled, trace_log_path, "post_refine:skip mask_none")
        return contour
    x0, y0, x1, y1 = bbox
    roi = image_np[y0:y1, x0:x1]
    if roi.size == 0:
        emit_trace(trace_enabled, trace_log_path, "post_refine:skip roi_empty")
        return contour
    k = max(1, int(morph_kernel))
    if k % 2 == 0:
        k += 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker, iterations=max(0, int(close_iter)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker, iterations=max(0, int(open_iter)))
    c0 = largest_contour_from_mask(m)
    if c0 is None:
        emit_trace(trace_enabled, trace_log_path, "post_refine:skip largest_contour_none")
        return contour
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(gray, 40, 120)
    c1 = active_contour_like(c0, edge, iters=10, alpha=0.2, beta=0.3, search_radius=3)
    eps = max(0.5, float(smooth_eps) * cv2.arcLength(c1.astype(np.float32), True))
    c2 = cv2.approxPolyDP(c1.astype(np.float32), eps, True)[:, 0, :].astype(np.float32)
    c2[:, 0] += x0
    c2[:, 1] += y0
    if c2.shape[0] < 3:
        emit_trace(trace_enabled, trace_log_path, "post_refine:skip refined_too_short")
        return contour
    orig_area = float(abs(cv2.contourArea(np.asarray(contour, dtype=np.float32))))
    refined_area = float(abs(cv2.contourArea(c2.astype(np.float32))))
    area_ratio = refined_area / max(1e-6, orig_area)
    if refined_area <= 0.0 or area_ratio < float(min_keep_area_ratio):
        emit_trace(
            trace_enabled,
            trace_log_path,
            f"post_refine:revert area_ratio={area_ratio:.4f} orig_area={orig_area:.1f} refined_area={refined_area:.1f}",
        )
        return contour
    emit_trace(
        trace_enabled,
        trace_log_path,
        f"post_refine:done pts={int(c2.shape[0])} area_ratio={area_ratio:.4f}",
    )
    return c2
