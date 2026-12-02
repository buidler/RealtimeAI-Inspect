from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.generate_thesis_figures import (  # noqa: E402
    _load_json,
    _resolve_annotation_sample_paths,
    _resolve_project_path,
    _draw_cn_text,
    load_image,
    parse_yolo_polygon_label,
)


def _bbox_from_points(points: np.ndarray) -> tuple[int, int, int, int]:
    x, y, w, h = cv2.boundingRect(points.astype(np.int32))
    return x, y, x + w, y + h


def _bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)
    inter_w = max(0, inter_x1 - inter_x0)
    inter_h = max(0, inter_y1 - inter_y0)
    inter = inter_w * inter_h
    area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1, (bx1 - bx0) * (by1 - by0))
    return inter / float(area_a + area_b - inter)


def _select_best_mask_contour(mask_gray: np.ndarray, target_box: tuple[int, int, int, int]) -> np.ndarray:
    contours, _ = cv2.findContours((mask_gray > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Failed to find mask contour")

    tx0, ty0, tx1, ty1 = target_box
    expand = 180
    ex0, ey0, ex1, ey1 = tx0 - expand, ty0 - expand, tx1 + expand, ty1 + expand
    tcx = (tx0 + tx1) / 2.0
    tcy = (ty0 + ty1) / 2.0
    tw = max(1.0, tx1 - tx0)
    th = max(1.0, ty1 - ty0)

    best_contour = contours[0]
    best_score = -1e18
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        box = (x, y, x + w, y + h)
        inter_x0 = max(box[0], ex0)
        inter_y0 = max(box[1], ey0)
        inter_x1 = min(box[2], ex1)
        inter_y1 = min(box[3], ey1)
        inter = max(0, inter_x1 - inter_x0) * max(0, inter_y1 - inter_y0)
        cover = inter / float(max(1, w * h))
        iou = _bbox_iou(box, target_box)
        cx = x + w / 2.0
        cy = y + h / 2.0
        dist = np.hypot((cx - tcx) / tw, (cy - tcy) / th)
        score = cover * 3.0 + iou * 5.0 - dist
        if score > best_score:
            best_score = score
            best_contour = contour
    return best_contour.reshape(-1, 2)


def _draw_label(canvas: np.ndarray, text: str, pos: tuple[int, int]) -> np.ndarray:
    x, y = pos
    pad = 10
    box_w = 44
    box_h = 44
    cv2.rectangle(canvas, (x - pad, y - pad), (x - pad + box_w, y - pad + box_h), (255, 255, 255), -1)
    cv2.rectangle(canvas, (x - pad, y - pad), (x - pad + box_w, y - pad + box_h), (0, 0, 255), 3)
    return _draw_cn_text(canvas, text, (x, y - 2), 28, (0, 0, 0))


def main() -> None:
    summary = _load_json(PROJECT_ROOT / "output" / "final_decision_diag_v4_1_det045" / "summary.json")
    row = next(r for r in summary["rows"] if r.get("image_stem") == "00109" and int(r.get("instance_idx", -1)) == 52)
    gt_bbox = tuple(int(v) for v in row["gt_bbox"])
    class_id = int(row["class_id"])

    data_root = PROJECT_ROOT / "dataset" / "data"
    image_path, label_path = _resolve_annotation_sample_paths(data_root, "00109")
    image = load_image(image_path)
    instances = parse_yolo_polygon_label(label_path, image.shape)
    gt_polygon = max([poly for cls, poly in instances if cls == class_id], key=lambda poly: _bbox_iou(_bbox_from_points(poly), gt_bbox))

    ref_mask = cv2.cvtColor(load_image(_resolve_project_path(PROJECT_ROOT, "output/error_decompose_v4_1_det045/ref_masks/00109_ref_mask.png")), cv2.COLOR_BGR2GRAY)
    final_mask = cv2.cvtColor(load_image(_resolve_project_path(PROJECT_ROOT, "output/error_decompose_v4_1_det045/final_masks/00109_final_mask.png")), cv2.COLOR_BGR2GRAY)
    ref_polygon = _select_best_mask_contour(ref_mask, gt_bbox)
    final_polygon = _select_best_mask_contour(final_mask, gt_bbox)

    boxes = [_bbox_from_points(gt_polygon), _bbox_from_points(ref_polygon), _bbox_from_points(final_polygon)]
    x0 = max(0, min(box[0] for box in boxes) - 120)
    y0 = max(0, min(box[1] for box in boxes) - 120)
    x1 = min(image.shape[1], max(box[2] for box in boxes) + 120)
    y1 = min(image.shape[0], max(box[3] for box in boxes) + 120)

    crop = image[y0:y1, x0:x1].copy()
    crop = cv2.addWeighted(crop, 0.96, np.full_like(crop, 255), 0.04, 0.0)

    local_a_anchor = np.array([390, 575], dtype=np.float32)
    local_b_anchor = np.array([725, 610], dtype=np.float32)

    candidate_polys: list[np.ndarray] = []
    for _, poly in instances:
        bx0, by0, bx1, by1 = _bbox_from_points(poly)
        cx = (bx0 + bx1) / 2.0
        cy = (by0 + by1) / 2.0
        if x0 <= cx <= x1 and y0 <= cy <= y1 and cy > y0 + 0.45 * (y1 - y0):
            candidate_polys.append(poly)

    def _nearest_poly(anchor: np.ndarray, used: set[int]) -> np.ndarray:
        best_idx = -1
        best_dist = 1e18
        for idx, poly in enumerate(candidate_polys):
            if idx in used:
                continue
            local = poly.astype(np.float32).copy()
            local[:, 0] -= x0
            local[:, 1] -= y0
            center = local.mean(axis=0)
            dist = np.linalg.norm(center - anchor)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        used.add(best_idx)
        return candidate_polys[best_idx]

    used: set[int] = set()
    poly_a = _nearest_poly(local_a_anchor, used)
    poly_b = _nearest_poly(local_b_anchor, used)

    for poly in [poly_a, poly_b]:
        local = poly.astype(np.int32).copy()
        local[:, 0] -= x0
        local[:, 1] -= y0
        cv2.polylines(crop, [local.reshape(-1, 1, 2)], True, (0, 0, 255), 5, lineType=cv2.LINE_AA)

    local_a = poly_a.astype(np.int32).copy()
    local_a[:, 0] -= x0
    local_a[:, 1] -= y0
    local_b = poly_b.astype(np.int32).copy()
    local_b[:, 0] -= x0
    local_b[:, 1] -= y0

    crop = _draw_label(crop, "A", (int(local_a[:, 0].mean()) - 6, int(local_a[:, 1].mean()) - 24))
    crop = _draw_label(crop, "B", (int(local_b[:, 0].mean()) - 6, int(local_b[:, 1].mean()) - 24))

    out_path = PROJECT_ROOT.parent / "docs" / "diagrams" / "figure4-10_post_refine_case_candidates.png"
    cv2.imencode(".png", crop)[1].tofile(str(out_path))
    print(out_path)


if __name__ == "__main__":
    main()
