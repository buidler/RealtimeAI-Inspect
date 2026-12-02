import argparse
import json
import os
from pathlib import Path
import sys
from datetime import datetime
import traceback

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
 # 线程限制用于降低 OpenCV/Torch 在某些环境下的并行不稳定风险。

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
torch.set_num_threads(1)
if hasattr(torch, "set_num_interop_threads"):
    torch.set_num_interop_threads(1)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core import YAMLConfig
from src.misc.blade_marks import DEFAULT_BLADE_MARK_VERSION
from src.misc.blade_marks import V2_BLADE_MARK_VERSION
from src.misc.blade_marks import V3_BLADE_MARK_VERSION
from src.misc.blade_marks import V3_1_BLADE_MARK_VERSION
from src.misc.blade_marks import V4_BLADE_MARK_VERSION
from src.misc.blade_marks import V4_1_BLADE_MARK_VERSION
from src.misc.blade_marks import V4_2_BLADE_MARK_VERSION
from src.misc.blade_marks import V4_3_BLADE_MARK_VERSION
from src.misc.blade_marks import get_build_blade_mark_mask
from src.misc.blade_marks import get_remove_blade_marks
from src.misc.blade_marks import list_blade_mark_versions
from src.misc.boundary_head import load_boundary_head
from src.misc.candidate_debug import save_candidate_records_json
from src.misc.candidate_selection import contour_bounds as modular_contour_bounds
from src.misc.candidate_selection import prefer_outer_contours as modular_prefer_outer_contours
from src.misc.candidate_selection import prepare_candidates_v3 as modular_prepare_candidates_v3
from src.misc.candidate_selection import shape_metrics as modular_shape_metrics
from src.misc.contour_post_refine import contour_to_full_mask as modular_contour_to_full_mask
from src.misc.contour_post_refine import merge_box_with_contour as modular_merge_box_with_contour
from src.misc.contour_post_refine import refine_contour_post as modular_refine_contour_post
from src.misc.refiner_infer import load_refiner_model
from src.misc.detector_infer import box_iou as detector_box_iou
from src.misc.detector_infer import run_detector_boxes_merged_with_scores
from src.misc.detector_infer import run_detector_boxes_with_scores
from src.misc.detector_infer import soft_nms_gaussian as detector_soft_nms
from src.misc.infer_trace import emit_trace as modular_emit_trace
from src.misc.infer_trace import list_images as modular_list_images
from src.misc.infer_trace import opencv_preprocess as modular_opencv_preprocess
from src.misc.infer_trace import resolve_path as modular_resolve_path
from tools.interactive_dump_boundary_patches import _build_sam
from references.deploy.rtdetrv2_hqsam_infer import (
    _contours_from_box,
    _filter_long_thin_contours,
    _filter_traditional_contours_with_hqsam,
    _select_best_hqsam_contour,
)

# V2 增强版流程：
# - 增加 OpenCV 预处理 + Soft-NMS + 可选后精修。
# - 提供追踪日志钩子，用于定位静默失败等原生运行时问题。
# - 可通过参数对“精度-面积-稳定性”做可控折中。
#
# -------------------- 参数位置速查（便于调参） --------------------
# 1) 参数定义入口：main() 内的 parser.add_argument(...)
# 2) 运行入口：main() -> run_single(...)
# 3) 关键生效位置：
#    - score-thr / soft-nms-*：_boxes_after_threshold_and_softnms 链路（run_single 内）
#    - trad-*/edge-*/overlap-iou-thr/score-low-thr/min-*：
#      _prepare_candidates_v3(...) 的轮廓融合门控
#    - clahe-*/bilateral-*/sharpen/disable-opencv-preproc：
#      _opencv_preprocess(...)
#    - disable-post-refine/post-refine-open-iter：
#      _refine_contour_post(...)
# -------------------------------------------------------------

def _emit_trace(enabled, log_path, msg):
    # 统一追踪输出：
    # - 控制台实时打印
    # - 可选写入日志文件，便于定位在哪个阶段停止
    if not enabled:
        return
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if log_path:
        with Path(log_path).open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _resolve_path(raw_path, field_name, allow_missing=False):
    # 与 V1 一致的路径解析策略，避免因 cwd 变化导致找不到文件。
    p = Path(raw_path).expanduser()
    candidates = [p]
    if not p.is_absolute():
        candidates.append(PROJECT_ROOT / p)
        candidates.append(Path.cwd() / p)
    seen = set()
    ordered = []
    for c in candidates:
        k = str(c)
        if k not in seen:
            seen.add(k)
            ordered.append(c)
    for c in ordered:
        if c.exists():
            return c.resolve()
    if allow_missing:
        return ordered[0].resolve()
    tried = ", ".join(str(c.resolve()) for c in ordered)
    raise FileNotFoundError(f"{field_name} not found: {raw_path}. tried: {tried}")


def _list_images(image_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_dir = Path(image_dir).resolve()
    if not image_dir.exists():
        raise FileNotFoundError(f"image_dir not found: {image_dir}")
    return sorted([p for p in image_dir.rglob("*") if p.suffix.lower() in exts])


def _polyline_length(pts):
    if pts is None or len(pts) < 2:
        return 0.0
    arr = np.asarray(pts, dtype=np.float32)
    diffs = np.diff(np.vstack([arr, arr[0]]), axis=0)
    return float(np.sqrt((diffs ** 2).sum(axis=1)).sum())


def _is_edge_hugging(pts, box, thr=3.0, frac=0.85):
    if pts is None or len(pts) < 3:
        return False
    arr = np.asarray(pts, dtype=np.float32)
    x0, y0, x1, y1 = [float(v) for v in box]
    dist_edge = np.minimum.reduce(
        [
            arr[:, 0] - x0,
            arr[:, 1] - y0,
            x1 - arr[:, 0],
            y1 - arr[:, 1],
        ]
    )
    return float((dist_edge < thr).mean()) > frac


def _polygon_overlap_with_mask(pts, hq_mask, image_size):
    if hq_mask is None or pts is None or len(pts) < 3:
        return 0.0
    w, h = image_size
    mask_im = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask_im)
    draw.polygon([(float(p[0]), float(p[1])) for p in pts], outline=1, fill=1)
    poly = np.array(mask_im, dtype=bool)
    denom = poly.sum()
    if denom == 0:
        return 0.0
    inter = poly & hq_mask.astype(bool)
    return float(inter.sum()) / float(denom)


def _blade_overlap_for_contour(contour, blade_mask, image_size):
    if blade_mask is None or contour is None:
        return 0.0
    return _polygon_overlap_with_mask(contour, blade_mask, image_size)


def _blade_overlap_for_contour_v4(contour, blade_mask, image_shape, dilate_radius=9, roi_pad=24):
    if blade_mask is None or contour is None or len(contour) < 3:
        return 0.0
    h, w = blade_mask.shape[:2]
    base_overlap = _polygon_overlap_with_mask(contour, blade_mask, (w, h))
    contour_mask = _contour_to_full_mask(contour, image_shape)
    if contour_mask.max() == 0:
        return base_overlap
    dilated_mask = contour_mask
    if int(dilate_radius) > 0:
        k = int(dilate_radius) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated_mask = cv2.dilate(contour_mask.astype(np.uint8), kernel, iterations=1)
    dilated_area = float(np.count_nonzero(dilated_mask))
    dilated_overlap = float(np.count_nonzero((dilated_mask > 0) & (blade_mask > 0))) / max(1.0, dilated_area)
    bx0, by0, bx1, by1 = _merge_box_with_contour(np.asarray(_contour_bounds(contour), dtype=np.float32), contour, image_shape, pad=max(0, int(roi_pad)))
    x0 = max(0, int(np.floor(bx0)))
    y0 = max(0, int(np.floor(by0)))
    x1 = min(w, int(np.ceil(bx1)))
    y1 = min(h, int(np.ceil(by1)))
    roi_overlap = 0.0
    if x1 > x0 and y1 > y0:
        roi = blade_mask[y0:y1, x0:x1]
        roi_overlap = float(np.count_nonzero(roi > 0)) / max(1.0, float(roi.size))
    return max(base_overlap, dilated_overlap, roi_overlap)


def _should_fallback_to_hq_relaxed(trad_score, hq_score, pos_frac_thr, margin, trad_max_pos_frac, hq_min_pos_frac):
    if _should_fallback_to_hq(trad_score, hq_score, pos_frac_thr, margin):
        return True
    if trad_score is None or hq_score is None:
        return False
    trad_pos = float(trad_score.get("pos_frac", 0.0))
    hq_pos = float(hq_score.get("pos_frac", 0.0))
    return trad_pos <= float(trad_max_pos_frac) and hq_pos >= float(hq_min_pos_frac)


def _should_force_hq_on_trad_with_blade(trad_score, hq_score, trad_max_pos_frac, hq_min_pos_frac, min_pos_gap):
    if trad_score is None or hq_score is None:
        return False
    trad_pos = float(trad_score.get("pos_frac", 0.0))
    hq_pos = float(hq_score.get("pos_frac", 0.0))
    return (
        trad_pos <= float(trad_max_pos_frac)
        and hq_pos >= float(hq_min_pos_frac)
        and (hq_pos - trad_pos) >= float(min_pos_gap)
    )


def _should_fallback_to_hq_head_gate_relaxed(rejected_score, hq_score, pos_frac_thr, trad_max_pos_frac, hq_min_pos_frac, min_gap):
    if rejected_score is None or hq_score is None:
        return False
    rejected_pos = float(rejected_score.get("pos_frac", 0.0))
    hq_pos = float(hq_score.get("pos_frac", 0.0))
    min_hq_pos = max(float(pos_frac_thr), float(hq_min_pos_frac))
    return (
        rejected_pos <= float(trad_max_pos_frac)
        and hq_pos >= min_hq_pos
        and (hq_pos - rejected_pos) >= float(min_gap)
    )


def _contour_bounds(contour):
    if contour is None or len(contour) < 3:
        return None
    arr = np.asarray(contour, dtype=np.float32)
    x0, y0 = arr.min(axis=0)
    x1, y1 = arr.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def _merge_box_with_contour(box, contour, image_shape, pad=6):
    if contour is None or len(contour) < 3:
        return box
    h, w = image_shape[:2]
    bx0, by0, bx1, by1 = [float(v) for v in box]
    cx0, cy0, cx1, cy1 = _contour_bounds(contour)
    x0 = max(0.0, min(bx0, cx0) - float(pad))
    y0 = max(0.0, min(by0, cy0) - float(pad))
    x1 = min(float(w), max(bx1, cx1) + float(pad))
    y1 = min(float(h), max(by1, cy1) + float(pad))
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def _draw_contour_local(canvas, contour, crop_x0, crop_y0, color, thickness=2):
    if contour is None or len(contour) < 3:
        return
    pts = np.asarray(contour, dtype=np.float32).copy()
    pts[:, 0] -= float(crop_x0)
    pts[:, 1] -= float(crop_y0)
    pts = pts.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [pts], True, color, thickness=thickness, lineType=cv2.LINE_AA)


def _save_blade_v2_debug_panels(
    image_np,
    blade_mask,
    blade_debug_records,
    image_stem,
    save_dir,
    debug_dir_name="blade_v2_debug",
    trace_enabled=False,
    trace_log_path=None,
):
    if blade_mask is None or not blade_debug_records:
        return
    debug_dir = Path(save_dir) / str(debug_dir_name)
    debug_dir.mkdir(parents=True, exist_ok=True)
    h, w = image_np.shape[:2]
    for rec in blade_debug_records:
        crop_bounds = [rec["box"][0], rec["box"][1], rec["box"][2], rec["box"][3]]
        for contour in (rec.get("trad_contour"), rec.get("hq_contour"), rec.get("final_contour")):
            bounds = _contour_bounds(contour)
            if bounds is None:
                continue
            crop_bounds[0] = min(crop_bounds[0], bounds[0])
            crop_bounds[1] = min(crop_bounds[1], bounds[1])
            crop_bounds[2] = max(crop_bounds[2], bounds[2])
            crop_bounds[3] = max(crop_bounds[3], bounds[3])
        pad = 48
        x0 = max(0, int(np.floor(crop_bounds[0])) - pad)
        y0 = max(0, int(np.floor(crop_bounds[1])) - pad)
        x1 = min(w, int(np.ceil(crop_bounds[2])) + pad)
        y1 = min(h, int(np.ceil(crop_bounds[3])) + pad)
        if x1 <= x0 or y1 <= y0:
            continue

        crop_bgr = cv2.cvtColor(image_np[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
        mask_crop = blade_mask[y0:y1, x0:x1] > 0
        overlay = crop_bgr.copy()
        if mask_crop.any():
            overlay[mask_crop] = (overlay[mask_crop] * 0.55 + np.array([0, 0, 255]) * 0.45).astype(np.uint8)
        _draw_contour_local(overlay, rec.get("trad_contour"), x0, y0, (0, 220, 0), thickness=2)
        _draw_contour_local(overlay, rec.get("hq_contour"), x0, y0, (255, 200, 0), thickness=2)
        _draw_contour_local(overlay, rec.get("final_contour"), x0, y0, (0, 255, 255), thickness=3)
        bx0, by0, bx1, by1 = [int(v) for v in rec["box"]]
        cv2.rectangle(overlay, (bx0 - x0, by0 - y0), (bx1 - x0, by1 - y0), (255, 255, 255), 1, cv2.LINE_AA)

        footer = np.full((142, overlay.shape[1], 3), 245, dtype=np.uint8)
        trad_pos_frac = float(rec.get("trad_head_pos_frac", -1.0))
        hq_pos_frac = float(rec.get("hq_head_pos_frac", -1.0))
        info_lines = [
            f"{image_stem} box={rec['box_idx']} final={rec['final_source']}",
            (
                f"trad_blade_overlap={float(rec['trad_blade_overlap']):.4f} "
                f"hq_blade_overlap={float(rec['hq_blade_overlap']):.4f}"
            ),
            (
                f"trad_head_pos_frac={trad_pos_frac:.4f} "
                f"hq_head_pos_frac={hq_pos_frac:.4f}"
            ),
            (
                f"evidence_pixels={int(rec['blade_pixels'])} "
                f"bbox=({bx0},{by0},{bx1},{by1})"
            ),
            str(rec.get("decision_note", "green=trad  orange=hq  yellow=final  red=blade_mask")),
        ]
        y = 26
        for line in info_lines:
            cv2.putText(footer, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
            y += 24

        panel = np.concatenate([overlay, footer], axis=0)
        out_path = debug_dir / f"{image_stem}_box{int(rec['box_idx']):02d}_{rec['final_source']}.jpg"
        cv2.imwrite(str(out_path), panel)
        _emit_trace(trace_enabled, trace_log_path, f"{debug_dir_name}:saved path={out_path}")


def _debug_dir_name_for_blade_version(blade_mark_version):
    if blade_mark_version == V4_2_BLADE_MARK_VERSION:
        return "blade_v4_2_debug"
    if blade_mark_version == V4_1_BLADE_MARK_VERSION:
        return "blade_v4_1_debug"
    if blade_mark_version == V3_1_BLADE_MARK_VERSION:
        return "blade_v3_1_debug"
    if blade_mark_version == V4_BLADE_MARK_VERSION:
        return "blade_v4_debug"
    if blade_mark_version == V3_BLADE_MARK_VERSION:
        return "blade_v3_debug"
    return "blade_v2_debug"


def _save_blade_debug_records_json(
    blade_debug_records,
    image_stem,
    save_dir,
    debug_dir_name,
    trace_enabled=False,
    trace_log_path=None,
):
    if not blade_debug_records:
        return
    debug_dir = Path(save_dir) / str(debug_dir_name)
    debug_dir.mkdir(parents=True, exist_ok=True)
    summary_records = []
    for rec in blade_debug_records:
        summary_records.append(
            {
                "image_stem": str(image_stem),
                "box_idx": int(rec["box_idx"]),
                "box": [float(v) for v in rec["box"]],
                "final_source": str(rec["final_source"]),
                "trad_blade_overlap": float(rec["trad_blade_overlap"]),
                "hq_blade_overlap": float(rec["hq_blade_overlap"]),
                "blade_pixels": int(rec["blade_pixels"]),
                "trad_head_pos_frac": float(rec.get("trad_head_pos_frac", -1.0)),
                "hq_head_pos_frac": float(rec.get("hq_head_pos_frac", -1.0)),
                "has_blade_evidence": bool(rec.get("has_blade_evidence", False)),
                "decision_note": str(rec.get("decision_note", "")),
                "trad_bounds": list(_contour_bounds(rec.get("trad_contour")) or []),
                "hq_bounds": list(_contour_bounds(rec.get("hq_contour")) or []),
                "final_bounds": list(_contour_bounds(rec.get("final_contour")) or []),
            }
        )
    out_path = debug_dir / f"{image_stem}_records.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "image_stem": str(image_stem),
                "record_count": len(summary_records),
                "records": summary_records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    _emit_trace(trace_enabled, trace_log_path, f"{debug_dir_name}:saved_json path={out_path}")


def _box_iou(a, b):
    return detector_box_iou(a, b)


def _opencv_preprocess(
    image_np,
    clahe_clip=2.0,
    clahe_grid=8,
    bilateral_d=5,
    bilateral_sigma=35,
    sharpen=0.2,
    trace_enabled=False,
    trace_log_path=None,
):
    # 预处理链路（可关闭）：
    # RGB->LAB(局部对比度增强)->双边滤波(抑噪保边)->轻微锐化。
    # 目的：提高传统轮廓提取阶段的边界可见性与连贯性。
    _emit_trace(trace_enabled, trace_log_path, f"opencv_preprocess:start shape={tuple(image_np.shape)} dtype={image_np.dtype}")
    bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(int(clahe_grid), int(clahe_grid)))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    bgr2 = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    bgr3 = cv2.bilateralFilter(bgr2, int(bilateral_d), float(bilateral_sigma), float(bilateral_sigma))
    if sharpen > 0:
        blur = cv2.GaussianBlur(bgr3, (0, 0), 1.0)
        bgr3 = cv2.addWeighted(bgr3, 1.0 + float(sharpen), blur, -float(sharpen), 0)
    out = cv2.cvtColor(bgr3, cv2.COLOR_BGR2RGB)
    _emit_trace(trace_enabled, trace_log_path, f"opencv_preprocess:done shape={tuple(out.shape)}")
    return out


def _soft_nms_gaussian(boxes_np, scores_np, sigma=0.5, score_thr=0.2):
    # Soft-NMS（高斯衰减）：
    # 与硬阈值 NMS 不同，这里保留相邻目标，只降低其分数，减少漏检。
    return detector_soft_nms(boxes_np, scores_np, sigma=sigma, score_thr=score_thr)


def _shape_metrics(contour, box):
    # 形状质量指标：
    # - solidity：凹陷程度/噪声敏感性
    # - circularity：边界平滑程度
    # - area_ratio：轮廓面积相对检测框占比
    c = np.asarray(contour, dtype=np.float32)
    if c.shape[0] < 3:
        return {"solidity": 0.0, "circularity": 0.0, "area_ratio": 0.0}
    area = float(abs(cv2.contourArea(c)))
    peri = float(cv2.arcLength(c, True))
    hull = cv2.convexHull(c)
    hull_area = float(abs(cv2.contourArea(hull)))
    solidity = area / max(1e-6, hull_area)
    circularity = 4.0 * np.pi * area / max(1e-6, peri * peri)
    x0, y0, x1, y1 = [float(v) for v in box]
    box_area = max(1e-6, (x1 - x0) * (y1 - y0))
    area_ratio = area / box_area
    return {"solidity": float(solidity), "circularity": float(circularity), "area_ratio": float(area_ratio)}


def _contour_inclusion_ratio(inner_contour, outer_contour, sample_points=80):
    # 估计 inner 是否位于 outer 内部：返回采样点落在 outer 内部的比例。
    inner = np.asarray(inner_contour, dtype=np.float32)
    outer = np.asarray(outer_contour, dtype=np.float32)
    if inner.shape[0] < 3 or outer.shape[0] < 3:
        return 0.0
    step = max(1, inner.shape[0] // max(1, int(sample_points)))
    pts = inner[::step]
    inside = 0
    for p in pts:
        if cv2.pointPolygonTest(outer, (float(p[0]), float(p[1])), False) >= 0:
            inside += 1
    return float(inside) / float(max(1, pts.shape[0]))


def _prefer_outer_contours(candidates, inclusion_thr=0.88, iou_gate=0.2):
    # 去除“同一目标双轮廓（内外圈）”：
    # 若小轮廓大部分点位于大轮廓内部，则只保留外侧轮廓。
    if not candidates:
        return candidates

    def _area(c):
        return float(abs(cv2.contourArea(np.asarray(c["contour"], dtype=np.float32))))

    ordered = sorted(candidates, key=_area, reverse=True)
    kept = []
    for cand in ordered:
        drop = False
        for k in kept:
            if _box_iou(cand["bbox"], k["bbox"]) < float(iou_gate):
                continue
            ratio = _contour_inclusion_ratio(cand["contour"], k["contour"])
            if ratio >= float(inclusion_thr):
                drop = True
                break
        if not drop:
            kept.append(cand)
    return kept


def _contour_to_mask_local(contour, bbox, image_shape):
    # 将全局轮廓投影到 bbox 局部 mask，供形态学和边缘对齐使用。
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


def _contour_to_full_mask(contour, image_shape):
    # 将单条全局轮廓 rasterize 为整图掩膜，供 boundary head 的掩膜通道使用。
    h, w = image_shape[:2]
    if contour is None or len(contour) < 3:
        return np.zeros((h, w), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.asarray(contour, dtype=np.int32)], 1)
    return mask


def _score_contour_with_head(contour, image_np, hq_mask_full, trad_mask_full, head, device, sample_count=32, point_prob_thr=0.55):
    # 沿轮廓均匀采样多个 64x64 patch，保留“点级概率分布”而不是直接求整条均值。
    # 这样更贴近训练时的点级 patch 监督：先判断每个点像不像真边界，再汇总成轮廓级投票结果。
    if head is None or contour is None or len(contour) < 3:
        return None
    pts_arr = np.asarray(contour, dtype=np.float32)
    num_samples = min(max(8, int(sample_count)), len(pts_arr))
    idx = np.linspace(0, len(pts_arr) - 1, num_samples).astype(int)
    samples = pts_arr[idx]
    h, w = image_np.shape[:2]
    patch_size = 64
    half = patch_size // 2
    patches = []
    for x, y in samples:
        x = int(x)
        y = int(y)
        x0 = max(0, x - half)
        y0 = max(0, y - half)
        x1 = min(w, x + half)
        y1 = min(h, y + half)
        ph = y1 - y0
        pw = x1 - x0
        if ph <= 0 or pw <= 0:
            continue
        rgb = image_np[y0:y1, x0:x1, :]
        hq = hq_mask_full[y0:y1, x0:x1] if hq_mask_full is not None else np.zeros((ph, pw), dtype=np.uint8)
        trad = trad_mask_full[y0:y1, x0:x1] if trad_mask_full is not None else np.zeros((ph, pw), dtype=np.uint8)
        pad_rgb = np.zeros((patch_size, patch_size, 3), dtype=rgb.dtype)
        pad_hq = np.zeros((patch_size, patch_size), dtype=np.float32)
        pad_trad = np.zeros((patch_size, patch_size), dtype=np.float32)
        pad_rgb[:ph, :pw, :] = rgb
        pad_hq[:ph, :pw] = hq.astype(np.float32)
        pad_trad[:ph, :pw] = trad.astype(np.float32)
        rgb_t = torch.from_numpy(pad_rgb.transpose(2, 0, 1)).float() / 255.0
        hq_t = torch.from_numpy(pad_hq[None, ...])
        trad_t = torch.from_numpy(pad_trad[None, ...])
        patches.append(torch.cat([rgb_t, hq_t, trad_t], dim=0))
    if not patches:
        return None
    x_batch = torch.stack(patches, dim=0).to(device)
    with torch.inference_mode():
        logit = head(x_batch)
        probs = torch.sigmoid(logit).flatten().detach().cpu().numpy().astype(np.float32)
    if probs.size == 0:
        return None
    return {
        "mean_prob": float(probs.mean()),
        "median_prob": float(np.median(probs)),
        "pos_frac": float((probs >= float(point_prob_thr)).mean()),
        "low_q": float(np.quantile(probs, 0.25)),
        "high_q": float(np.quantile(probs, 0.75)),
        "num_samples": int(probs.size),
    }


def _is_contour_trusted_by_head(score_info, pos_frac_thr):
    # 第一版只做稳妥规则：
    # - 沿最终轮廓采样多个点；
    # - 若“像真边界”的点占比不足，则整条轮廓视为不可信。
    if score_info is None:
        return False
    return float(score_info["pos_frac"]) >= float(pos_frac_thr)


def _should_fallback_to_hq(rejected_score, hq_score, pos_frac_thr, margin):
    # 当当前 final_contour 被判为不可信时，只在 HQ 本身也“整体可信”
    # 且明显优于当前轮廓时，才回退到 HQ；否则直接丢弃。
    if hq_score is None:
        return False
    if float(hq_score["pos_frac"]) < float(pos_frac_thr):
        return False
    rejected_pos = float(rejected_score["pos_frac"]) if rejected_score is not None else 0.0
    return float(hq_score["pos_frac"]) >= rejected_pos + float(margin)


def _largest_contour_from_mask(mask):
    # 仅保留最大连通轮廓，减少碎片和噪点干扰。
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if cnt.shape[0] < 3:
        return None
    return cnt[:, 0, :].astype(np.float32)


def _active_contour_like(points, edge_map, iters=12, alpha=0.2, beta=0.35, search_radius=3):
    # 轻量“类主动轮廓”：
    # - alpha 控制平滑（邻点拉回）
    # - beta 控制向局部边缘点吸附
    # 目标是在不过度收缩的前提下，让边界更贴近真实边缘。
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


def _refine_contour_post(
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
    # 后精修：mask 形态学 + 边缘吸附 + 多边形平滑。
    # 注意：open_iter 越大，轮廓可能越“收”；面积偏小时可降低该值。
    _emit_trace(trace_enabled, trace_log_path, "post_refine:start")
    mask, bbox = _contour_to_mask_local(contour, box, image_np.shape)
    if mask is None:
        _emit_trace(trace_enabled, trace_log_path, "post_refine:skip mask_none")
        return contour
    x0, y0, x1, y1 = bbox
    roi = image_np[y0:y1, x0:x1]
    if roi.size == 0:
        _emit_trace(trace_enabled, trace_log_path, "post_refine:skip roi_empty")
        return contour
    k = max(1, int(morph_kernel))
    if k % 2 == 0:
        k += 1
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker, iterations=max(0, int(close_iter)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker, iterations=max(0, int(open_iter)))
    c0 = _largest_contour_from_mask(m)
    if c0 is None:
        _emit_trace(trace_enabled, trace_log_path, "post_refine:skip largest_contour_none")
        return contour
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(gray, 40, 120)
    c1 = _active_contour_like(c0, edge, iters=10, alpha=0.2, beta=0.3, search_radius=3)
    eps = max(0.5, float(smooth_eps) * cv2.arcLength(c1.astype(np.float32), True))
    c2 = cv2.approxPolyDP(c1.astype(np.float32), eps, True)[:, 0, :].astype(np.float32)
    c2[:, 0] += x0
    c2[:, 1] += y0
    if c2.shape[0] < 3:
        _emit_trace(trace_enabled, trace_log_path, "post_refine:skip refined_too_short")
        return contour
    orig_area = float(abs(cv2.contourArea(np.asarray(contour, dtype=np.float32))))
    refined_area = float(abs(cv2.contourArea(c2.astype(np.float32))))
    area_ratio = refined_area / max(1e-6, orig_area)
    if refined_area <= 0.0 or area_ratio < float(min_keep_area_ratio):
        _emit_trace(
            trace_enabled,
            trace_log_path,
            f"post_refine:revert area_ratio={area_ratio:.4f} orig_area={orig_area:.1f} refined_area={refined_area:.1f}",
        )
        return contour
    _emit_trace(
        trace_enabled,
        trace_log_path,
        f"post_refine:done pts={int(c2.shape[0])} area_ratio={area_ratio:.4f}",
    )
    return c2


def _prepare_candidates_v3(
    im_pil_trad,
    image_np_orig,
    boxes,
    soft_scores,
    predictor,
    use_hq_sam,
    trad_overlap_thr_low=0.28,
    trad_overlap_thr_high=0.45,
    trad_min_len_ratio_low=0.2,
    trad_min_len_ratio_high=0.35,
    edge_dist_thr=3.0,
    edge_frac_thr=0.85,
    overlap_iou_thr=0.35,
    min_solidity=0.62,
    min_area_ratio=0.08,
    score_low_thr=0.62,
    post_refine_open_iter=1,
    enable_post_refine=True,
    boundary_head=None,
    boundary_head_device=None,
    boundary_head_point_prob_thr=0.55,
    boundary_head_pos_frac_thr=0.60,
    boundary_head_margin=0.12,
    boundary_head_sample_count=32,
    blade_mask=None,
    blade_evidence_overlap_thr=0.22,
    blade_evidence_margin=0.08,
    blade_evidence_dilate_radius=9,
    blade_evidence_roi_pad=24,
    blade_mark_version=DEFAULT_BLADE_MARK_VERSION,
    blade_head_margin=0.08,
    blade_head_relaxed_trad_max=0.02,
    blade_head_relaxed_hq_min=0.05,
    blade_trad_force_trad_max=0.04,
    blade_trad_force_hq_min=0.05,
    blade_trad_force_min_gap=0.02,
    blade_head_gate_relaxed_trad_max=0.45,
    blade_head_gate_relaxed_hq_min=0.60,
    blade_head_gate_relaxed_min_gap=0.12,
    blade_debug_records=None,
    candidate_debug_records=None,
    trace_enabled=False,
    trace_log_path=None,
):
    # 相比 V1 使用更严格的形状门控来生成最终轮廓：
    # HQ-SAM/传统轮廓混合选择 + 对不规则轮廓执行可选后精修。
    # 关键差异：
    # - V1 主要看 overlap/len/风险；
    # - V2 在此基础上再加入 solidity/area_ratio 等形状质量约束。
    candidates = []
    if use_hq_sam and predictor is not None:
        predictor.set_image(image_np_orig)
    boxes_np_all = [b.detach().cpu().numpy() for b in boxes]
    for j, b in enumerate(boxes):
        _emit_trace(trace_enabled, trace_log_path, f"prepare:box_start idx={j}")
        b_np = boxes_np_all[j]
        s_j = float(soft_scores[j]) if j < len(soft_scores) else 0.0
        hq_mask = None
        hq_contour = None
        if use_hq_sam and predictor is not None:
            masks, _, _ = predictor.predict(box=b_np, multimask_output=True)
            hq_contour, hq_mask = _select_best_hqsam_contour(masks, b_np, conservative_boundary=False)
        if hq_mask is not None:
            ys_mask, xs_mask = np.nonzero(hq_mask)
            if ys_mask.size > 0:
                hx0, hx1 = int(xs_mask.min()), int(xs_mask.max()) + 1
                hy0, hy1 = int(ys_mask.min()), int(ys_mask.max()) + 1
                box_for_trad = np.array([hx0, hy0, hx1, hy1], dtype=b_np.dtype)
            else:
                box_for_trad = b_np
        else:
            box_for_trad = b_np

        trad_contours = _contours_from_box(im_pil_trad, box_for_trad, mask_hint=hq_mask)
        trad_contours = _filter_traditional_contours_with_hqsam(trad_contours, hq_mask, im_pil_trad.size)
        trad_contours = _filter_long_thin_contours(trad_contours, box_for_trad)

        trad_contour = None
        if trad_contours:
            trad_contour = np.asarray(trad_contours[0], dtype=np.float32)
            if trad_contour.shape[0] < 3:
                trad_contour = None
        if hq_contour is not None:
            hq_contour = np.asarray(hq_contour, dtype=np.float32)
            if hq_contour.shape[0] < 3:
                hq_contour = None

        neigh_iou = 0.0
        for k, bk in enumerate(boxes_np_all):
            if k == j:
                continue
            neigh_iou = max(neigh_iou, _box_iou(b_np, bk))

        final_contour = None
        final_source = None
        final_status = "pending"
        hq_mask_full = (
            hq_mask.astype(np.uint8)
            if hq_mask is not None
            else (_contour_to_full_mask(hq_contour, image_np_orig.shape) if hq_contour is not None else np.zeros(image_np_orig.shape[:2], dtype=np.uint8))
        )
        trad_mask_full = _contour_to_full_mask(trad_contour, image_np_orig.shape) if trad_contour is not None else np.zeros(image_np_orig.shape[:2], dtype=np.uint8)
        if blade_mark_version in (V4_BLADE_MARK_VERSION, V4_1_BLADE_MARK_VERSION, V4_2_BLADE_MARK_VERSION, V4_3_BLADE_MARK_VERSION):
            trad_blade_overlap = _blade_overlap_for_contour_v4(
                trad_contour,
                blade_mask,
                image_np_orig.shape,
                dilate_radius=blade_evidence_dilate_radius,
                roi_pad=blade_evidence_roi_pad,
            )
            hq_blade_overlap = _blade_overlap_for_contour_v4(
                hq_contour,
                blade_mask,
                image_np_orig.shape,
                dilate_radius=blade_evidence_dilate_radius,
                roi_pad=blade_evidence_roi_pad,
            )
        else:
            trad_blade_overlap = _blade_overlap_for_contour(trad_contour, blade_mask, im_pil_trad.size)
            hq_blade_overlap = _blade_overlap_for_contour(hq_contour, blade_mask, im_pil_trad.size)
        trad_score = None
        hq_score = None
        decision_note = "green=trad  orange=hq  yellow=final  red=blade_mask"
        blade_joint_with_head = blade_mark_version in (V3_BLADE_MARK_VERSION, V3_1_BLADE_MARK_VERSION, V4_BLADE_MARK_VERSION, V4_1_BLADE_MARK_VERSION, V4_2_BLADE_MARK_VERSION, V4_3_BLADE_MARK_VERSION)
        blade_gate_head_fallback = blade_mark_version in (V3_1_BLADE_MARK_VERSION, V4_BLADE_MARK_VERSION, V4_1_BLADE_MARK_VERSION, V4_2_BLADE_MARK_VERSION, V4_3_BLADE_MARK_VERSION)
        blade_relaxed_joint = blade_mark_version in (V4_1_BLADE_MARK_VERSION, V4_2_BLADE_MARK_VERSION, V4_3_BLADE_MARK_VERSION)
        blade_force_trad_switch = blade_mark_version == V4_2_BLADE_MARK_VERSION
        blade_relaxed_head_gate = blade_mark_version == V4_3_BLADE_MARK_VERSION
        has_blade_contact = blade_mask is not None and (trad_blade_overlap > 0.0 or hq_blade_overlap > 0.0)
        has_blade_evidence = (
            blade_mask is not None
            and (
                trad_blade_overlap >= float(blade_evidence_overlap_thr)
                or hq_blade_overlap >= float(blade_evidence_overlap_thr)
            )
        )
        prefer_hq_by_blade = (
            blade_mask is not None
            and trad_contour is not None
            and hq_contour is not None
            and trad_blade_overlap >= float(blade_evidence_overlap_thr)
            and trad_blade_overlap >= hq_blade_overlap + float(blade_evidence_margin)
        )
        if prefer_hq_by_blade:
            if blade_joint_with_head:
                if boundary_head is None or boundary_head_device is None:
                    prefer_hq_by_blade = False
                    decision_note = "v3 joint fallback disabled: boundary head unavailable"
                    _emit_trace(
                        trace_enabled,
                        trace_log_path,
                        f"prepare:blade_head_unavailable idx={j} trad_blade_overlap={trad_blade_overlap:.4f}",
                    )
                else:
                    trad_score = _score_contour_with_head(
                        trad_contour,
                        image_np_orig,
                        hq_mask_full,
                        trad_mask_full,
                        boundary_head,
                        boundary_head_device,
                        sample_count=boundary_head_sample_count,
                        point_prob_thr=boundary_head_point_prob_thr,
                    )
                    hq_score = _score_contour_with_head(
                        hq_contour,
                        image_np_orig,
                        hq_mask_full,
                        trad_mask_full,
                        boundary_head,
                        boundary_head_device,
                        sample_count=boundary_head_sample_count,
                        point_prob_thr=boundary_head_point_prob_thr,
                    )
                    if blade_relaxed_joint:
                        joint_fallback = _should_fallback_to_hq_relaxed(
                            trad_score,
                            hq_score,
                            boundary_head_pos_frac_thr,
                            blade_head_margin,
                            blade_head_relaxed_trad_max,
                            blade_head_relaxed_hq_min,
                        )
                    else:
                        joint_fallback = _should_fallback_to_hq(
                            trad_score,
                            hq_score,
                            boundary_head_pos_frac_thr,
                            blade_head_margin,
                        )
                    if joint_fallback:
                        decision_note = (
                            "v4.3 relaxed joint fallback"
                            if blade_mark_version == V4_3_BLADE_MARK_VERSION
                            else (
                                "v4.2 relaxed joint fallback"
                                if blade_mark_version == V4_2_BLADE_MARK_VERSION
                                else (
                                    "v4.1 relaxed joint fallback"
                                    if blade_mark_version == V4_1_BLADE_MARK_VERSION
                                    else ("v4 wider-roi joint fallback" if blade_mark_version == V4_BLADE_MARK_VERSION else "v3 joint fallback: blade overlap + boundary head")
                                )
                            )
                        )
                        _emit_trace(
                            trace_enabled,
                            trace_log_path,
                            (
                                f"prepare:blade_head_fallback_hq idx={j} "
                                f"trad_blade_overlap={trad_blade_overlap:.4f} hq_blade_overlap={hq_blade_overlap:.4f} "
                                f"trad_pos_frac={float(trad_score['pos_frac']) if trad_score is not None else -1.0:.4f} "
                                f"hq_pos_frac={float(hq_score['pos_frac']) if hq_score is not None else -1.0:.4f}"
                                f"{' mode=relaxed' if blade_relaxed_joint else ''}"
                            ),
                        )
                    else:
                        prefer_hq_by_blade = False
                        decision_note = (
                            "v4.3 keep trad: head did not support relaxed fallback"
                            if blade_mark_version == V4_3_BLADE_MARK_VERSION
                            else (
                                "v4.2 keep trad: head did not support relaxed fallback"
                                if blade_mark_version == V4_2_BLADE_MARK_VERSION
                                else (
                                    "v4.1 keep trad: head did not support relaxed fallback"
                                    if blade_mark_version == V4_1_BLADE_MARK_VERSION
                                    else ("v4 wider-roi keep trad: head did not support fallback" if blade_mark_version == V4_BLADE_MARK_VERSION else "v3 keep trad: blade overlap only, head did not support fallback")
                                )
                            )
                        )
                        _emit_trace(
                            trace_enabled,
                            trace_log_path,
                            (
                                f"prepare:blade_head_keep_original idx={j} "
                                f"trad_blade_overlap={trad_blade_overlap:.4f} hq_blade_overlap={hq_blade_overlap:.4f} "
                                f"trad_pos_frac={float(trad_score['pos_frac']) if trad_score is not None else -1.0:.4f} "
                                f"hq_pos_frac={float(hq_score['pos_frac']) if hq_score is not None else -1.0:.4f}"
                            ),
                        )
            else:
                _emit_trace(
                    trace_enabled,
                    trace_log_path,
                    (
                        f"prepare:blade_fallback_hq idx={j} "
                        f"trad_blade_overlap={trad_blade_overlap:.4f} hq_blade_overlap={hq_blade_overlap:.4f}"
                    ),
                )
        if trad_contour is not None and hq_contour is not None:
            trad_edge = _is_edge_hugging(trad_contour, b_np, thr=edge_dist_thr, frac=edge_frac_thr)
            overlap = _polygon_overlap_with_mask(trad_contour, hq_mask, im_pil_trad.size)
            trad_len = _polyline_length(trad_contour)
            hq_len = _polyline_length(hq_contour)
            len_ratio = trad_len / max(1e-6, hq_len)
            shape = _shape_metrics(trad_contour, b_np)
            shape_good = shape["solidity"] >= min_solidity and shape["area_ratio"] >= min_area_ratio
            trad_high = (not trad_edge) and overlap >= trad_overlap_thr_high and len_ratio >= trad_min_len_ratio_high and shape_good
            trad_mid = overlap >= trad_overlap_thr_low and len_ratio >= trad_min_len_ratio_low and shape_good
            risky = neigh_iou >= overlap_iou_thr
            score_low = s_j < float(score_low_thr)
            # 分支优先级：
            # 1) trad_high：质量高时优先保留传统轮廓细节；
            # 2) trad_mid：中等质量时更保守，避免在拥挤区域误选；
            # 3) 兜底回退到 HQ-SAM，保证稳定性。
            if trad_high and not (risky and score_low):
                if prefer_hq_by_blade:
                    final_contour = hq_contour
                    final_source = "hq_blade_head_fallback" if blade_joint_with_head else "hq_blade_fallback"
                else:
                    final_contour = trad_contour
                    final_source = "trad"
            elif trad_mid and not risky and not score_low:
                if prefer_hq_by_blade:
                    final_contour = hq_contour
                    final_source = "hq_blade_head_fallback" if blade_joint_with_head else "hq_blade_fallback"
                else:
                    final_contour = trad_contour
                    final_source = "trad"
            else:
                final_contour = hq_contour
                final_source = "hq"
        elif trad_contour is not None:
            shape = _shape_metrics(trad_contour, b_np)
            trad_edge = _is_edge_hugging(trad_contour, b_np, thr=edge_dist_thr, frac=edge_frac_thr)
            if shape["solidity"] >= min_solidity and shape["area_ratio"] >= min_area_ratio and not trad_edge:
                final_contour = trad_contour
                final_source = "trad"
                if blade_mask is not None and trad_blade_overlap >= float(blade_evidence_overlap_thr):
                    _emit_trace(
                        trace_enabled,
                        trace_log_path,
                        f"prepare:blade_warn_keep_trad idx={j} trad_blade_overlap={trad_blade_overlap:.4f}",
                    )
        elif hq_contour is not None:
            final_contour = hq_contour
            final_source = "hq"

        if blade_force_trad_switch and final_source == "trad" and hq_contour is not None and has_blade_contact and boundary_head is not None and boundary_head_device is not None:
            if trad_score is None:
                trad_score = _score_contour_with_head(
                    trad_contour,
                    image_np_orig,
                    hq_mask_full,
                    trad_mask_full,
                    boundary_head,
                    boundary_head_device,
                    sample_count=boundary_head_sample_count,
                    point_prob_thr=boundary_head_point_prob_thr,
                )
            if hq_score is None:
                hq_score = _score_contour_with_head(
                    hq_contour,
                    image_np_orig,
                    hq_mask_full,
                    trad_mask_full,
                    boundary_head,
                    boundary_head_device,
                    sample_count=boundary_head_sample_count,
                    point_prob_thr=boundary_head_point_prob_thr,
                )
            if has_blade_evidence and _should_force_hq_on_trad_with_blade(
                trad_score,
                hq_score,
                blade_trad_force_trad_max,
                blade_trad_force_hq_min,
                blade_trad_force_min_gap,
            ):
                final_contour = hq_contour
                final_source = "hq_blade_trad_switch"
                decision_note = "v4.2 trad-targeted switch: blade evidence + boundary head"
                _emit_trace(
                    trace_enabled,
                    trace_log_path,
                    (
                        f"prepare:blade_trad_force_hq idx={j} "
                        f"trad_blade_overlap={trad_blade_overlap:.4f} hq_blade_overlap={hq_blade_overlap:.4f} "
                        f"trad_pos_frac={float(trad_score['pos_frac']) if trad_score is not None else -1.0:.4f} "
                        f"hq_pos_frac={float(hq_score['pos_frac']) if hq_score is not None else -1.0:.4f}"
                    ),
                )
            else:
                _emit_trace(
                    trace_enabled,
                    trace_log_path,
                    (
                        f"prepare:blade_trad_probe idx={j} "
                        f"trad_blade_overlap={trad_blade_overlap:.4f} hq_blade_overlap={hq_blade_overlap:.4f} "
                        f"trad_pos_frac={float(trad_score['pos_frac']) if trad_score is not None else -1.0:.4f} "
                        f"hq_pos_frac={float(hq_score['pos_frac']) if hq_score is not None else -1.0:.4f} "
                        f"has_blade_evidence={int(has_blade_evidence)}"
                    ),
                )

        if final_contour is not None and boundary_head is not None and boundary_head_device is not None:
            if final_source == "trad" and trad_score is not None:
                final_score = trad_score
            elif final_source in ("hq", "hq_blade_fallback", "hq_blade_head_fallback", "hq_blade_trad_switch") and hq_score is not None:
                final_score = hq_score
            else:
                final_score = _score_contour_with_head(
                    final_contour,
                    image_np_orig,
                    hq_mask_full,
                    trad_mask_full,
                    boundary_head,
                    boundary_head_device,
                    sample_count=boundary_head_sample_count,
                    point_prob_thr=boundary_head_point_prob_thr,
                )
            final_trusted = _is_contour_trusted_by_head(final_score, boundary_head_pos_frac_thr)
            if not final_trusted:
                _emit_trace(
                    trace_enabled,
                    trace_log_path,
                    f"prepare:head_reject idx={j} source={final_source} pos_frac={float(final_score['pos_frac']) if final_score is not None else -1.0:.4f}",
                )
                if final_source not in ("hq", "hq_blade_fallback", "hq_blade_head_fallback", "hq_blade_trad_switch") and hq_contour is not None:
                    if hq_score is None:
                        hq_score = _score_contour_with_head(
                            hq_contour,
                            image_np_orig,
                            hq_mask_full,
                            trad_mask_full,
                            boundary_head,
                            boundary_head_device,
                            sample_count=boundary_head_sample_count,
                            point_prob_thr=boundary_head_point_prob_thr,
                        )
                    standard_head_fallback = _should_fallback_to_hq(final_score, hq_score, boundary_head_pos_frac_thr, boundary_head_margin)
                    relaxed_gate_fallback = False
                    allow_head_fallback = True
                    if blade_gate_head_fallback and not has_blade_evidence:
                        if blade_relaxed_head_gate:
                            relaxed_gate_fallback = _should_fallback_to_hq_head_gate_relaxed(
                                final_score,
                                hq_score,
                                boundary_head_pos_frac_thr,
                                blade_head_gate_relaxed_trad_max,
                                blade_head_gate_relaxed_hq_min,
                                blade_head_gate_relaxed_min_gap,
                            )
                        if relaxed_gate_fallback:
                            _emit_trace(
                                trace_enabled,
                                trace_log_path,
                                (
                                    f"prepare:head_gate_relaxed_allow idx={j} "
                                    f"trad_pos_frac={float(final_score['pos_frac']) if final_score is not None else -1.0:.4f} "
                                    f"hq_pos_frac={float(hq_score['pos_frac']) if hq_score is not None else -1.0:.4f} "
                                    f"trad_blade_overlap={trad_blade_overlap:.4f} "
                                    f"hq_blade_overlap={hq_blade_overlap:.4f}"
                                ),
                            )
                        else:
                            allow_head_fallback = False
                            _emit_trace(
                                trace_enabled,
                                trace_log_path,
                                (
                                    f"prepare:head_gate_block idx={j} "
                                    f"trad_blade_overlap={trad_blade_overlap:.4f} "
                                    f"hq_blade_overlap={hq_blade_overlap:.4f}"
                                ),
                            )
                    if (allow_head_fallback and standard_head_fallback) or relaxed_gate_fallback:
                        final_contour = hq_contour
                        final_source = "hq"
                        _emit_trace(
                            trace_enabled,
                            trace_log_path,
                            (
                                f"prepare:head_fallback_hq idx={j} "
                                f"hq_pos_frac={float(hq_score['pos_frac']) if hq_score is not None else -1.0:.4f}"
                                f"{' mode=relaxed_gate' if relaxed_gate_fallback and not standard_head_fallback else ''}"
                            ),
                        )
                    else:
                        # 保守模式：如果 HQ 不足以形成明确回退，就继续保留原来的 final_contour，
                        # 避免把整根纤维的最终轮廓直接删掉。
                        _emit_trace(trace_enabled, trace_log_path, f"prepare:head_keep_original idx={j} reason=no_hq_fallback")
                else:
                    # 当前已经是 HQ，或没有 HQ 可回退时，也保留原 final_contour，
                    # 让 boundary head 先只承担“回退建议”而不是“删除开关”。
                    _emit_trace(trace_enabled, trace_log_path, f"prepare:head_keep_original idx={j} reason=hq_unavailable_or_same")

        if final_contour is None:
            final_status = "dropped"
            if candidate_debug_records is not None:
                candidate_debug_records.append(
                    {
                        "box_idx": int(j),
                        "box": tuple(float(v) for v in b_np),
                        "trad_contour": trad_contour.copy() if trad_contour is not None else None,
                        "hq_contour": hq_contour.copy() if hq_contour is not None else None,
                        "final_contour": None,
                        "final_source": str(final_source or ""),
                        "final_status": final_status,
                        "decision_note": str(decision_note),
                        "soft_score": float(s_j),
                        "neighbor_iou": float(neigh_iou),
                        "trad_blade_overlap": float(trad_blade_overlap),
                        "hq_blade_overlap": float(hq_blade_overlap),
                        "trad_head_pos_frac": float(trad_score["pos_frac"]) if trad_score is not None else -1.0,
                        "hq_head_pos_frac": float(hq_score["pos_frac"]) if hq_score is not None else -1.0,
                        "has_blade_evidence": bool(has_blade_evidence),
                        "irregular_before_refine": False,
                        "post_refine_applied": False,
                        "post_refine_kept": False,
                        "post_refine_area_ratio": -1.0,
                    }
                )
            _emit_trace(trace_enabled, trace_log_path, f"prepare:box_drop idx={j} reason=no_final_contour")
            continue
        irregular = _shape_metrics(final_contour, b_np)["circularity"] < 0.45 or _is_edge_hugging(final_contour, b_np, thr=edge_dist_thr, frac=0.9)
        post_refine_applied = False
        post_refine_kept = False
        post_refine_area_ratio = -1.0
        contour_before_refine = np.asarray(final_contour, dtype=np.float32).copy()
        # 只对“不规则”轮廓做后精修，避免对本来质量好的轮廓过度加工。
        if enable_post_refine and irregular:
            post_refine_applied = True
            refine_box = _merge_box_with_contour(b_np, final_contour, image_np_orig.shape, pad=6)
            final_contour = _refine_contour_post(
                final_contour,
                refine_box,
                image_np_orig,
                open_iter=post_refine_open_iter,
                trace_enabled=trace_enabled,
                trace_log_path=trace_log_path,
            )
            refined_arr = np.asarray(final_contour, dtype=np.float32)
            post_refine_area_ratio = float(
                abs(cv2.contourArea(refined_arr)) / max(1e-6, abs(cv2.contourArea(contour_before_refine)))
            )
            post_refine_kept = not np.array_equal(np.round(refined_arr, 2), np.round(contour_before_refine, 2))
        final_status = "kept"
        x0, y0 = final_contour.min(axis=0)
        x1, y1 = final_contour.max(axis=0)
        candidates.append(
            {
                "box_idx": j,
                "contour": final_contour,
                "bbox": (int(x0), int(y0), int(x1), int(y1)),
                "hq_mask": hq_mask.astype(np.uint8) if hq_mask is not None else None,
            }
        )
        if candidate_debug_records is not None:
            candidate_debug_records.append(
                {
                    "box_idx": int(j),
                    "box": tuple(float(v) for v in b_np),
                    "trad_contour": trad_contour.copy() if trad_contour is not None else None,
                    "hq_contour": hq_contour.copy() if hq_contour is not None else None,
                    "final_contour": final_contour.copy() if final_contour is not None else None,
                    "final_source": str(final_source or ""),
                    "final_status": final_status,
                    "decision_note": str(decision_note),
                    "soft_score": float(s_j),
                    "neighbor_iou": float(neigh_iou),
                    "trad_blade_overlap": float(trad_blade_overlap),
                    "hq_blade_overlap": float(hq_blade_overlap),
                    "trad_head_pos_frac": float(trad_score["pos_frac"]) if trad_score is not None else -1.0,
                    "hq_head_pos_frac": float(hq_score["pos_frac"]) if hq_score is not None else -1.0,
                    "has_blade_evidence": bool(has_blade_evidence),
                    "irregular_before_refine": bool(irregular),
                    "post_refine_applied": bool(post_refine_applied),
                    "post_refine_kept": bool(post_refine_kept),
                    "post_refine_area_ratio": float(post_refine_area_ratio),
                }
            )
        if blade_debug_records is not None and blade_mask is not None and (
            trad_blade_overlap > 0.0 or hq_blade_overlap > 0.0 or prefer_hq_by_blade
        ):
            blade_debug_records.append(
                {
                    "box_idx": int(j),
                    "box": tuple(float(v) for v in b_np),
                    "trad_contour": trad_contour.copy() if trad_contour is not None else None,
                    "hq_contour": hq_contour.copy() if hq_contour is not None else None,
                    "final_contour": final_contour.copy() if final_contour is not None else None,
                    "final_source": str(final_source),
                    "trad_blade_overlap": float(trad_blade_overlap),
                    "hq_blade_overlap": float(hq_blade_overlap),
                    "blade_pixels": int((blade_mask > 0).sum()),
                    "trad_head_pos_frac": float(trad_score["pos_frac"]) if trad_score is not None else -1.0,
                    "hq_head_pos_frac": float(hq_score["pos_frac"]) if hq_score is not None else -1.0,
                    "has_blade_evidence": bool(has_blade_evidence),
                    "decision_note": str(decision_note),
                }
            )
        _emit_trace(trace_enabled, trace_log_path, f"prepare:box_done idx={j} bbox=({int(x0)},{int(y0)},{int(x1)},{int(y1)})")
    return candidates


# 兼容旧 API，同时把主流程真正切到拆分后的模块实现。
_emit_trace = modular_emit_trace
_resolve_path = lambda raw_path, field_name, allow_missing=False: modular_resolve_path(
    raw_path,
    field_name,
    PROJECT_ROOT,
    allow_missing=allow_missing,
)
_list_images = modular_list_images
_contour_bounds = modular_contour_bounds
_merge_box_with_contour = modular_merge_box_with_contour
_contour_to_full_mask = modular_contour_to_full_mask
_opencv_preprocess = modular_opencv_preprocess
_shape_metrics = modular_shape_metrics
_refine_contour_post = modular_refine_contour_post
_prefer_outer_contours = modular_prefer_outer_contours
_prepare_candidates_v3 = modular_prepare_candidates_v3


def _build_rtdetr_model(config_path, ckpt_path, device):
    # 与 V1 一致：优先 EMA 权重，统一 deploy 路径。
    cfg = YAMLConfig(str(config_path), resume=str(ckpt_path))
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    if "ema" in checkpoint:
        state = checkpoint["ema"]["module"]
    else:
        state = checkpoint["model"]
    cfg.model.load_state_dict(state)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    return Model().to(device).eval()


def _draw_and_save(im_pil, boxes_np, candidates, save_dir, stem):
    # 红框是检测框，黑线是最终轮廓，便于快速肉眼评估“框与轮廓”一致性。
    drawer = ImageDraw.Draw(im_pil)
    for b in boxes_np:
        drawer.rectangle(list(b), outline="red")
    for c in candidates:
        pts = c["contour"]
        if pts is None or len(pts) < 3:
            continue
        pts_seq = [(float(p[0]), float(p[1])) for p in pts]
        drawer.line(pts_seq + [pts_seq[0]], fill="black", width=2)
    out_name = f"{stem}_hqsam_contours.jpg"
    out_path = save_dir / out_name
    im_pil.save(out_path)
    return out_path


def _save_final_mask(candidates, save_dir, stem, image_shape):
    h, w = image_shape[:2]
    final_mask = np.zeros((h, w), dtype=np.uint8)
    for candidate in candidates:
        contour = candidate.get("contour")
        if contour is None or len(contour) < 3:
            continue
        final_mask = np.maximum(final_mask, _contour_to_full_mask(contour, image_shape).astype(np.uint8) * 255)
    out_path = save_dir / f"{stem}_final_mask.png"
    cv2.imwrite(str(out_path), final_mask)
    return out_path


def run_single(
    model,
    predictor,
    image_path,
    device,
    score_thr,
    save_dir,
    trad_overlap_thr_low,
    trad_overlap_thr_high,
    trad_min_len_ratio_low,
    trad_min_len_ratio_high,
    edge_dist_thr,
    edge_frac_thr,
    overlap_iou_thr,
    soft_nms_sigma,
    soft_nms_score_thr,
    detector_proposal_mode,
    tile_size,
    tile_stride,
    clahe_clip,
    clahe_grid,
    bilateral_d,
    bilateral_sigma,
    sharpen,
    disable_opencv_preproc,
    remove_blade_marks,
    blade_canny_low,
    blade_canny_high,
    blade_line_min_len,
    blade_line_max_gap,
    blade_line_thickness,
    blade_angle_bin_deg,
    blade_min_lines_per_bin,
    blade_min_bin_ratio,
    blade_dilate_radius,
    blade_inpaint_radius,
    blade_mark_version,
    blade_evidence_overlap_thr,
    blade_evidence_margin,
    blade_evidence_dilate_radius,
    blade_evidence_roi_pad,
    blade_head_margin,
    blade_head_relaxed_trad_max,
    blade_head_relaxed_hq_min,
    blade_head_gate_relaxed_trad_max,
    blade_head_gate_relaxed_hq_min,
    blade_head_gate_relaxed_min_gap,
    disable_post_refine,
    min_solidity,
    min_area_ratio,
    score_low_thr,
    post_refine_open_iter,
    boundary_head=None,
    boundary_head_point_prob_thr=0.55,
    boundary_head_pos_frac_thr=0.60,
    boundary_head_margin=0.12,
    boundary_head_sample_count=32,
    refiner_model=None,
    refiner_input_size=160,
    refiner_prob_thr=0.5,
    refiner_abs_pad=24,
    refiner_pad_ratio=0.10,
    blade_trad_force_trad_max=0.04,
    blade_trad_force_hq_min=0.05,
    blade_trad_force_min_gap=0.02,
    debug_trace=False,
    debug_log_path=None,
):
    # 单图推理（支持可选诊断）：
    # 读图 -> 可选预处理 -> 检测 -> soft-nms -> 轮廓选择/精修 -> 保存。
    # 若出现静默失败，可开启 --debug-trace 并查看最后一个阶段日志。
    _emit_trace(debug_trace, debug_log_path, f"run_single:start image={image_path}")
    im_pil = Image.open(image_path).convert("RGB")
    image_np_orig = np.array(im_pil)
    _emit_trace(debug_trace, debug_log_path, f"run_single:image_loaded shape={tuple(image_np_orig.shape)}")
    image_np_base = image_np_orig
    blade_mask = np.zeros(image_np_orig.shape[:2], dtype=np.uint8)
    blade_debug_records = []
    if remove_blade_marks:
        if blade_mark_version in (V2_BLADE_MARK_VERSION, V3_BLADE_MARK_VERSION, V3_1_BLADE_MARK_VERSION, V4_BLADE_MARK_VERSION, V4_2_BLADE_MARK_VERSION, V4_3_BLADE_MARK_VERSION):
            build_blade_mark_mask_fn = get_build_blade_mark_mask(blade_mark_version)
            blade_mask = build_blade_mark_mask_fn(
                image_np_base,
                canny_low=blade_canny_low,
                canny_high=blade_canny_high,
                line_min_len=blade_line_min_len,
                line_max_gap=blade_line_max_gap,
                line_thickness=blade_line_thickness,
                angle_bin_deg=blade_angle_bin_deg,
                min_lines_per_bin=blade_min_lines_per_bin,
                min_bin_ratio=blade_min_bin_ratio,
                dilate_radius=blade_dilate_radius,
                trace_enabled=debug_trace,
                trace_log_path=debug_log_path,
                emit_trace=_emit_trace,
            )
            _emit_trace(
                debug_trace,
                debug_log_path,
                (
                    f"run_single:blade_evidence_enabled version={blade_mark_version} "
                    f"pixels={int((blade_mask > 0).sum())}"
                ),
            )
        else:
            remove_blade_marks_fn = get_remove_blade_marks(blade_mark_version)
            image_np_base, blade_mask = remove_blade_marks_fn(
                image_np_base,
                canny_low=blade_canny_low,
                canny_high=blade_canny_high,
                line_min_len=blade_line_min_len,
                line_max_gap=blade_line_max_gap,
                line_thickness=blade_line_thickness,
                angle_bin_deg=blade_angle_bin_deg,
                min_lines_per_bin=blade_min_lines_per_bin,
                min_bin_ratio=blade_min_bin_ratio,
                dilate_radius=blade_dilate_radius,
                inpaint_radius=blade_inpaint_radius,
                trace_enabled=debug_trace,
                trace_log_path=debug_log_path,
                emit_trace=_emit_trace,
            )
        _emit_trace(
            debug_trace,
            debug_log_path,
            f"run_single:blade_marks_enabled version={blade_mark_version} pixels={int((blade_mask > 0).sum())}",
        )
    if disable_opencv_preproc:
        _emit_trace(debug_trace, debug_log_path, "run_single:opencv_preproc_disabled")
        image_np_proc = image_np_base
    else:
        image_np_proc = _opencv_preprocess(
            image_np_base,
            clahe_clip=clahe_clip,
            clahe_grid=clahe_grid,
            bilateral_d=bilateral_d,
            bilateral_sigma=bilateral_sigma,
            sharpen=sharpen,
            trace_enabled=debug_trace,
            trace_log_path=debug_log_path,
        )
    im_pil_proc = Image.fromarray(image_np_proc)
    _emit_trace(debug_trace, debug_log_path, "run_single:model_infer:start")
    if detector_proposal_mode == "merged":
        box_np, soft_scores = run_detector_boxes_merged_with_scores(
            model=model,
            image_pil=im_pil_proc,
            device=device,
            score_thr=score_thr,
            soft_nms_sigma=soft_nms_sigma,
            soft_nms_score_thr=soft_nms_score_thr,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
    else:
        box_np, soft_scores = run_detector_boxes_with_scores(
            model=model,
            image_pil=im_pil_proc,
            device=device,
            score_thr=score_thr,
            soft_nms_sigma=soft_nms_sigma,
            soft_nms_score_thr=soft_nms_score_thr,
        )
    _emit_trace(debug_trace, debug_log_path, "run_single:model_infer:done")
    if box_np.shape[0] == 0:
        _emit_trace(debug_trace, debug_log_path, "run_single:no_boxes_after_thr")
        final_mask_out = _save_final_mask([], save_dir, Path(image_path).stem, image_np_orig.shape)
        _emit_trace(debug_trace, debug_log_path, f"run_single:final_mask_saved path={final_mask_out}")
        return _draw_and_save(im_pil, np.zeros((0, 4), dtype=np.float32), [], save_dir, Path(image_path).stem)
    box_t = torch.from_numpy(box_np).to(device=device, dtype=torch.float32)
    candidate_debug_records = []
    candidates = _prepare_candidates_v3(
        im_pil_proc,
        image_np_base,
        box_t,
        soft_scores,
        predictor,
        predictor is not None,
        trad_overlap_thr_low=trad_overlap_thr_low,
        trad_overlap_thr_high=trad_overlap_thr_high,
        trad_min_len_ratio_low=trad_min_len_ratio_low,
        trad_min_len_ratio_high=trad_min_len_ratio_high,
        edge_dist_thr=edge_dist_thr,
        edge_frac_thr=edge_frac_thr,
        overlap_iou_thr=overlap_iou_thr,
        min_solidity=min_solidity,
        min_area_ratio=min_area_ratio,
        score_low_thr=score_low_thr,
        post_refine_open_iter=post_refine_open_iter,
        enable_post_refine=not disable_post_refine,
        boundary_head=boundary_head,
        boundary_head_device=device,
        boundary_head_point_prob_thr=boundary_head_point_prob_thr,
        boundary_head_pos_frac_thr=boundary_head_pos_frac_thr,
        boundary_head_margin=boundary_head_margin,
        boundary_head_sample_count=boundary_head_sample_count,
        refiner_model=refiner_model,
        refiner_device=device,
        refiner_input_size=refiner_input_size,
        refiner_prob_thr=refiner_prob_thr,
        refiner_abs_pad=refiner_abs_pad,
        refiner_pad_ratio=refiner_pad_ratio,
        blade_mask=blade_mask if remove_blade_marks and blade_mark_version in (V2_BLADE_MARK_VERSION, V3_BLADE_MARK_VERSION, V3_1_BLADE_MARK_VERSION, V4_BLADE_MARK_VERSION, V4_1_BLADE_MARK_VERSION, V4_2_BLADE_MARK_VERSION, V4_3_BLADE_MARK_VERSION) else None,
        blade_evidence_overlap_thr=blade_evidence_overlap_thr,
        blade_evidence_margin=blade_evidence_margin,
        blade_evidence_dilate_radius=blade_evidence_dilate_radius,
        blade_evidence_roi_pad=blade_evidence_roi_pad,
        blade_mark_version=blade_mark_version,
        blade_head_margin=blade_head_margin,
        blade_head_relaxed_trad_max=blade_head_relaxed_trad_max,
        blade_head_relaxed_hq_min=blade_head_relaxed_hq_min,
        blade_head_gate_relaxed_trad_max=blade_head_gate_relaxed_trad_max,
        blade_head_gate_relaxed_hq_min=blade_head_gate_relaxed_hq_min,
        blade_head_gate_relaxed_min_gap=blade_head_gate_relaxed_min_gap,
        blade_trad_force_trad_max=blade_trad_force_trad_max,
        blade_trad_force_hq_min=blade_trad_force_hq_min,
        blade_trad_force_min_gap=blade_trad_force_min_gap,
        blade_debug_records=blade_debug_records if remove_blade_marks and blade_mark_version in (V2_BLADE_MARK_VERSION, V3_BLADE_MARK_VERSION, V3_1_BLADE_MARK_VERSION, V4_BLADE_MARK_VERSION, V4_1_BLADE_MARK_VERSION, V4_2_BLADE_MARK_VERSION, V4_3_BLADE_MARK_VERSION) else None,
        candidate_debug_records=candidate_debug_records,
        trace_enabled=debug_trace,
        trace_log_path=debug_log_path,
    )
    candidates = _prefer_outer_contours(candidates)
    candidate_records_path = save_candidate_records_json(
        candidate_records=candidate_debug_records,
        image_stem=Path(image_path).stem,
        save_dir=save_dir,
        debug_dir_name="candidate_debug",
    )
    if candidate_records_path is not None:
        _emit_trace(debug_trace, debug_log_path, f"candidate_debug:saved_json path={candidate_records_path}")
    if remove_blade_marks and blade_mark_version in (V2_BLADE_MARK_VERSION, V3_BLADE_MARK_VERSION, V3_1_BLADE_MARK_VERSION, V4_BLADE_MARK_VERSION, V4_1_BLADE_MARK_VERSION, V4_2_BLADE_MARK_VERSION, V4_3_BLADE_MARK_VERSION) and blade_debug_records:
        debug_dir_name = _debug_dir_name_for_blade_version(blade_mark_version)
        _save_blade_v2_debug_panels(
            image_np=image_np_orig,
            blade_mask=blade_mask,
            blade_debug_records=blade_debug_records,
            image_stem=Path(image_path).stem,
            save_dir=save_dir,
            debug_dir_name=debug_dir_name,
            trace_enabled=debug_trace,
            trace_log_path=debug_log_path,
        )
        _save_blade_debug_records_json(
            blade_debug_records=blade_debug_records,
            image_stem=Path(image_path).stem,
            save_dir=save_dir,
            debug_dir_name=debug_dir_name,
            trace_enabled=debug_trace,
            trace_log_path=debug_log_path,
        )
    _emit_trace(debug_trace, debug_log_path, f"run_single:draw_save:start candidates={len(candidates)}")
    final_mask_out = _save_final_mask(candidates, save_dir, Path(image_path).stem, image_np_orig.shape)
    _emit_trace(debug_trace, debug_log_path, f"run_single:final_mask_saved path={final_mask_out}")
    out = _draw_and_save(im_pil, box_np, candidates, save_dir, Path(image_path).stem)
    _emit_trace(debug_trace, debug_log_path, f"run_single:done out={out}")
    return out


def main():
    parser = argparse.ArgumentParser()
    # ========== A. 基础输入/输出与模型配置 ==========
    # config/resume：RT-DETRv2 模型配置与权重位置。
    # im-file/image-dir：单图或目录批量输入（二选一或都给）。
    # device：cuda/cpu 推理设备。
    # save-dir：输出 *_hqsam_contours.jpg 的目录。
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True)
    parser.add_argument("-f", "--im-file", type=str, default="")
    parser.add_argument("--image-dir", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # score-thr：第一道检测框阈值。
    # - 调高：框更少，误检下降但漏检增多（暗部容易丢）。
    # - 调低：框更多，召回提升但后续负担和误检风险上升。
    parser.add_argument("--score-thr", type=float, default=0.6)
    parser.add_argument("--save-dir", type=str, required=True)
    # use-hq-sam：是否启用 HQ-SAM 掩膜分支。
    # hq-sam-checkpoint/model-type：HQ-SAM 权重与模型规格。
    parser.add_argument("--use-hq-sam", action="store_true")
    parser.add_argument("--hq-sam-checkpoint", type=str, default=None)
    parser.add_argument("--hq-sam-model-type", type=str, default="vit_l")
    # boundary-head-ckpt：
    # - 可选挂载训练好的 boundary head，对 v3 已选出的 final_contour 做“可信度过滤”。
    # - 不传时保持纯几何规则；传入后会先保留原 v3 选择，再判断这条最终轮廓是否可信。
    # - 若当前 final_contour 不可信且 HQ 本身更可信，则回退到 HQ；否则直接丢弃该候选。
    parser.add_argument("--boundary-head-ckpt", type=str, default="")
    # boundary-head-point-prob-thr：单点 patch 被视为“像真边界”的概率阈值。
    # boundary-head-pos-frac-thr：整条 final_contour 上，“真边界点”占比至少达到多少才算可信。
    # boundary-head-margin：当 final_contour 被拒绝时，HQ 至少要比它高出多少正点占比才允许回退。
    # boundary-head-sample-count：沿 final_contour 取多少点评分；更贴近你现在的点级监督口径。
    parser.add_argument("--boundary-head-point-prob-thr", type=float, default=0.55)
    parser.add_argument("--boundary-head-pos-frac-thr", type=float, default=0.60)
    parser.add_argument("--boundary-head-margin", type=float, default=0.12)
    parser.add_argument("--boundary-head-sample-count", type=int, default=32)
    parser.add_argument("--refiner-ckpt", type=str, default="")
    parser.add_argument("--refiner-input-size", type=int, default=160)
    parser.add_argument("--refiner-prob-thr", type=float, default=0.5)
    parser.add_argument("--refiner-abs-pad", type=int, default=24)
    parser.add_argument("--refiner-pad-ratio", type=float, default=0.10)

    # ========== B. 轮廓融合核心阈值（传统轮廓 vs HQ-SAM） ==========
    # trad-overlap-thr-low/high：
    # - 传统轮廓与 HQ 掩膜的重叠率门槛，决定传统轮廓能否被采纳。
    # - 调低：更包容传统轮廓；调高：更依赖 HQ-SAM 轮廓。
    # trad-min-len-ratio-low/high：
    # - 传统轮廓长度 / HQ 轮廓长度 的比例门槛。
    # - 调低：允许较短或不完整轮廓；调高：只保留更完整轮廓。
    # edge-dist-thr / edge-frac-thr：
    # - 判定“贴框边伪轮廓”的规则，避免把检测框边缘当有效目标。
    # - edge-dist-thr 越大、edge-frac-thr 越低：越容易判为贴边伪轮廓。
    # overlap-iou-thr：
    # - 检测框之间 IoU 超过此值即判为“拥挤/重叠风险”。
    # - 调高：更少触发风险分支（更宽松）；调低：更保守。
    # Light 参考参数：
    # trad-overlap-thr-low=0.28, trad-overlap-thr-high=0.45
    # trad-min-len-ratio-low=0.20, trad-min-len-ratio-high=0.35
    # edge-dist-thr=3.0, edge-frac-thr=0.85, overlap-iou-thr=0.35
    parser.add_argument("--trad-overlap-thr-low", type=float, default=0.28)
    parser.add_argument("--trad-overlap-thr-high", type=float, default=0.45)
    parser.add_argument("--trad-min-len-ratio-low", type=float, default=0.20)
    parser.add_argument("--trad-min-len-ratio-high", type=float, default=0.35)
    parser.add_argument("--edge-dist-thr", type=float, default=3.0)
    parser.add_argument("--edge-frac-thr", type=float, default=0.85)
    parser.add_argument("--overlap-iou-thr", type=float, default=0.35)
    # ========== C. 检测后处理（框级 Soft-NMS） ==========
    # soft-nms-sigma：高斯衰减强度。
    # - 越小衰减越强；越大衰减越缓。
    # soft-nms-score-thr：Soft-NMS 后最终保留阈值。
    # - 调低：保留更多候选框；调高：更严格过滤。
    parser.add_argument("--soft-nms-sigma", type=float, default=0.5)
    # Light 参考参数：soft-nms-score-thr=0.16
    parser.add_argument("--soft-nms-score-thr", type=float, default=0.16)
    parser.add_argument(
        "--detector-proposal-mode",
        type=str,
        default="full",
        choices=["full", "merged"],
    )
    parser.add_argument("--tile-size", type=int, default=1536)
    parser.add_argument("--tile-stride", type=int, default=1024)

    # ========== D. 图像预处理（可选） ==========
    # clahe-clip/grid：局部对比度增强强度与网格。
    # bilateral-d/sigma：双边滤波强度（抑噪保边）。
    # sharpen：锐化强度（过大可能引入伪边）。
    # disable-opencv-preproc：关闭上述预处理链路。
    parser.add_argument("--clahe-clip", type=float, default=2.0)
    parser.add_argument("--clahe-grid", type=int, default=8)
    parser.add_argument("--bilateral-d", type=int, default=5)
    parser.add_argument("--bilateral-sigma", type=float, default=35.0)
    parser.add_argument("--sharpen", type=float, default=0.2)
    parser.add_argument("--disable-opencv-preproc", action="store_true")
    # ========== E. 刀痕消除（可选） ==========
    # remove-blade-marks：
    # - 使用“近直线 + 方向集中”的线结构检测，先找疑似刀痕，再用 inpaint 修复。
    # - 目标是先压掉刀痕干扰，再进入 v3 + HQSAM。
    # blade-canny-low/high：刀痕边缘检测阈值。
    # blade-line-min-len/max-gap：Hough 线段最短长度与允许断裂。
    # blade-line-thickness：把疑似刀痕线段写入 mask 时的基础宽度。
    # blade-angle-bin-deg：方向聚类角度桶宽；越小越严格要求“斜率一致”。
    # blade-min-lines-per-bin：一个方向桶里至少多少条线，才认为是系统性刀痕。
    # blade-min-bin-ratio：保留方向桶所需的长度和占主峰长度和的比例。
    # blade-dilate-radius：把细线膨胀成修复区域的半径。
    # blade-inpaint-radius：OpenCV inpaint 修复半径。
    # blade-mark-version：选择刀痕探索版本，便于做 V0/V1 对比。
    # blade-evidence-overlap-thr/margin：
    # - 在 V2/V3/V4/V4.1 生效，控制“传统轮廓是否更像落在刀痕上”。
    # - 若 trad 与 blade mask 重叠过高，且明显高于 HQ，则进入 blade fallback 候选。
    # blade-evidence-dilate-radius / blade-evidence-roi-pad：
    # - 在 V4/V4.1 生效，把 evidence 从 contour 本身扩展到更宽的局部 ROI。
    # blade-head-margin：
    # - 在 V3/V4/V4.1 生效；当 blade overlap 已支持回退后，HQ 的 boundary-head pos_frac
    #   还需要至少高出 trad 多少，才允许真正触发联合回退。
    # blade-head-relaxed-*：
    # - 在 V4.1/V4.2/V4.3 生效；若 trad 的 pos_frac 很低且 HQ 至少达到基本质量线，也允许触发回退。
    # blade-head-gate-relaxed-*：
    # - 仅在 V4.3 生效；当 trad 被 head reject、HQ 明显更可信时，即使没有 blade evidence 也允许一次受控的 HQ fallback。
    parser.add_argument("--remove-blade-marks", action="store_true")
    parser.add_argument(
        "--blade-mark-version",
        type=str,
        default=DEFAULT_BLADE_MARK_VERSION,
        choices=list_blade_mark_versions(),
    )
    parser.add_argument("--blade-canny-low", type=float, default=60.0)
    parser.add_argument("--blade-canny-high", type=float, default=160.0)
    parser.add_argument("--blade-line-min-len", type=float, default=80.0)
    parser.add_argument("--blade-line-max-gap", type=float, default=12.0)
    parser.add_argument("--blade-line-thickness", type=int, default=3)
    parser.add_argument("--blade-angle-bin-deg", type=float, default=12.0)
    parser.add_argument("--blade-min-lines-per-bin", type=int, default=3)
    parser.add_argument("--blade-min-bin-ratio", type=float, default=0.35)
    parser.add_argument("--blade-dilate-radius", type=int, default=2)
    parser.add_argument("--blade-inpaint-radius", type=float, default=3.0)
    parser.add_argument("--blade-evidence-overlap-thr", type=float, default=0.22)
    parser.add_argument("--blade-evidence-margin", type=float, default=0.08)
    parser.add_argument("--blade-evidence-dilate-radius", type=int, default=9)
    parser.add_argument("--blade-evidence-roi-pad", type=int, default=24)
    parser.add_argument("--blade-head-margin", type=float, default=0.08)
    parser.add_argument("--blade-head-relaxed-trad-max", type=float, default=0.02)
    parser.add_argument("--blade-head-relaxed-hq-min", type=float, default=0.05)
    parser.add_argument("--blade-trad-force-trad-max", type=float, default=0.04)
    parser.add_argument("--blade-trad-force-hq-min", type=float, default=0.05)
    parser.add_argument("--blade-trad-force-min-gap", type=float, default=0.02)
    parser.add_argument("--blade-head-gate-relaxed-trad-max", type=float, default=0.45)
    parser.add_argument("--blade-head-gate-relaxed-hq-min", type=float, default=0.60)
    parser.add_argument("--blade-head-gate-relaxed-min-gap", type=float, default=0.12)
    # ========== F. 后精修与形状门控 ==========
    # disable-post-refine / enable-post-refine：
    # - 控制是否执行后精修（形态学 + 边缘吸附 + 平滑）。
    # min-solidity：
    # - 传统轮廓实体度门槛；低于该值更可能被判为噪声/破碎轮廓。
    # min-area-ratio：
    # - 轮廓面积 / 检测框面积的最小比例门槛，过滤过小碎片。
    # score-low-thr：
    # - 低置信分支阈值；低于此分数时在拥挤场景更保守。
    # post-refine-open-iter：
    # - 后精修开运算迭代次数；越大越容易“收缩”细小结构。
    # Light 参考参数：min-solidity=0.58, min-area-ratio=0.05, score-low-thr=0.56
    parser.add_argument("--disable-post-refine", action="store_true")
    parser.add_argument("--enable-post-refine", action="store_true")
    parser.add_argument("--min-solidity", type=float, default=0.58)
    parser.add_argument("--min-area-ratio", type=float, default=0.05)
    parser.add_argument("--score-low-thr", type=float, default=0.56)
    parser.add_argument("--post-refine-open-iter", type=int, default=1)
    # ========== G. 调试与续跑 ==========
    # debug-trace/debug-log-path：记录阶段日志，用于定位中断点。
    # skip-existing：批处理时跳过已存在输出，便于断点续跑。
    parser.add_argument("--debug-trace", action="store_true")
    parser.add_argument("--debug-log-path", type=str, default="")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    # 默认开启后精修；仅在显式传 --disable-post-refine 时关闭。
    if args.enable_post_refine:
        args.disable_post_refine = False

    config_path = _resolve_path(args.config, "config")
    ckpt_path = _resolve_path(args.resume, "resume")
    save_dir = _resolve_path(args.save_dir, "save_dir", allow_missing=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = _build_rtdetr_model(config_path, ckpt_path, device)
    predictor = None
    boundary_head = None
    refiner_model = None
    if args.use_hq_sam:
        predictor = _build_sam(args.hq_sam_checkpoint, args.hq_sam_model_type, device)
    if args.boundary_head_ckpt:
        boundary_head = load_boundary_head(_resolve_path(args.boundary_head_ckpt, "boundary_head_ckpt"), device)
        boundary_head.eval()
    if args.refiner_ckpt:
        refiner_model, _ = load_refiner_model(_resolve_path(args.refiner_ckpt, "refiner_ckpt"), str(device))
    image_paths = []
    if args.im_file:
        image_paths.append(_resolve_path(args.im_file, "im_file"))
    if args.image_dir:
        image_paths.extend(_list_images(_resolve_path(args.image_dir, "image_dir")))
    if not image_paths:
        raise RuntimeError("im_file and image_dir are both empty")
    uniq = []
    seen = set()
    for p in image_paths:
        k = str(p.resolve())
        if k not in seen:
            seen.add(k)
            uniq.append(p.resolve())
    for i, p in enumerate(uniq, start=1):
        out_file = save_dir / f"{p.stem}_hqsam_contours.jpg"
        if args.skip_existing and out_file.exists():
            print(f"[{i}/{len(uniq)}] skip existing {out_file}")
            continue
        try:
            if args.debug_trace:
                _emit_trace(True, args.debug_log_path, f"main:image_start idx={i}/{len(uniq)} path={p}")
            out = run_single(
                model=model,
                predictor=predictor,
                image_path=p,
                device=device,
                score_thr=args.score_thr,
                save_dir=save_dir,
                trad_overlap_thr_low=args.trad_overlap_thr_low,
                trad_overlap_thr_high=args.trad_overlap_thr_high,
                trad_min_len_ratio_low=args.trad_min_len_ratio_low,
                trad_min_len_ratio_high=args.trad_min_len_ratio_high,
                edge_dist_thr=args.edge_dist_thr,
                edge_frac_thr=args.edge_frac_thr,
                overlap_iou_thr=args.overlap_iou_thr,
                soft_nms_sigma=args.soft_nms_sigma,
                soft_nms_score_thr=args.soft_nms_score_thr,
                detector_proposal_mode=args.detector_proposal_mode,
                tile_size=args.tile_size,
                tile_stride=args.tile_stride,
                clahe_clip=args.clahe_clip,
                clahe_grid=args.clahe_grid,
                bilateral_d=args.bilateral_d,
                bilateral_sigma=args.bilateral_sigma,
                sharpen=args.sharpen,
                disable_opencv_preproc=args.disable_opencv_preproc,
                remove_blade_marks=args.remove_blade_marks,
                blade_canny_low=args.blade_canny_low,
                blade_canny_high=args.blade_canny_high,
                blade_line_min_len=args.blade_line_min_len,
                blade_line_max_gap=args.blade_line_max_gap,
                blade_line_thickness=args.blade_line_thickness,
                blade_angle_bin_deg=args.blade_angle_bin_deg,
                blade_min_lines_per_bin=args.blade_min_lines_per_bin,
                blade_min_bin_ratio=args.blade_min_bin_ratio,
                blade_dilate_radius=args.blade_dilate_radius,
                blade_inpaint_radius=args.blade_inpaint_radius,
                blade_mark_version=args.blade_mark_version,
                blade_evidence_overlap_thr=args.blade_evidence_overlap_thr,
                blade_evidence_margin=args.blade_evidence_margin,
                blade_evidence_dilate_radius=args.blade_evidence_dilate_radius,
                blade_evidence_roi_pad=args.blade_evidence_roi_pad,
                blade_head_margin=args.blade_head_margin,
                blade_head_relaxed_trad_max=args.blade_head_relaxed_trad_max,
                blade_head_relaxed_hq_min=args.blade_head_relaxed_hq_min,
                blade_head_gate_relaxed_trad_max=args.blade_head_gate_relaxed_trad_max,
                blade_head_gate_relaxed_hq_min=args.blade_head_gate_relaxed_hq_min,
                blade_head_gate_relaxed_min_gap=args.blade_head_gate_relaxed_min_gap,
                blade_trad_force_trad_max=args.blade_trad_force_trad_max,
                blade_trad_force_hq_min=args.blade_trad_force_hq_min,
                blade_trad_force_min_gap=args.blade_trad_force_min_gap,
                disable_post_refine=args.disable_post_refine,
                min_solidity=args.min_solidity,
                min_area_ratio=args.min_area_ratio,
                score_low_thr=args.score_low_thr,
                post_refine_open_iter=args.post_refine_open_iter,
                boundary_head=boundary_head,
                boundary_head_point_prob_thr=args.boundary_head_point_prob_thr,
                boundary_head_pos_frac_thr=args.boundary_head_pos_frac_thr,
                boundary_head_margin=args.boundary_head_margin,
                boundary_head_sample_count=args.boundary_head_sample_count,
                refiner_model=refiner_model,
                refiner_input_size=args.refiner_input_size,
                refiner_prob_thr=args.refiner_prob_thr,
                refiner_abs_pad=args.refiner_abs_pad,
                refiner_pad_ratio=args.refiner_pad_ratio,
                debug_trace=args.debug_trace,
                debug_log_path=args.debug_log_path,
            )
            print(f"[{i}/{len(uniq)}] saved result to {out}")
            if args.debug_trace:
                _emit_trace(True, args.debug_log_path, f"main:image_done idx={i}/{len(uniq)} path={p}")
        except Exception as ex:
            im_fallback = Image.open(p).convert("RGB")
            im_fallback.save(out_file)
            print(f"[{i}/{len(uniq)}] fallback save {out_file} due to {ex}")
            if args.debug_trace:
                _emit_trace(True, args.debug_log_path, f"main:image_exception idx={i}/{len(uniq)} path={p} err={ex}")
                _emit_trace(True, args.debug_log_path, traceback.format_exc().rstrip())


if __name__ == "__main__":
    main()
