import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from references.deploy.rtdetrv2_hqsam_infer import _contours_from_box
from references.deploy.rtdetrv2_hqsam_infer import _filter_long_thin_contours
from src.misc.contour_post_refine import contour_bounds
from src.misc.contour_post_refine import contour_to_full_mask
from src.misc.contour_post_refine import merge_box_with_contour
from src.misc.contour_post_refine import refine_contour_post
from src.misc.detector_infer import box_iou
from src.misc.infer_trace import emit_trace
from src.misc.refiner_infer import refine_contour_with_model


def polyline_length(pts):
    if pts is None or len(pts) < 2:
        return 0.0
    arr = np.asarray(pts, dtype=np.float32)
    diffs = np.diff(np.vstack([arr, arr[0]]), axis=0)
    return float(np.sqrt((diffs ** 2).sum(axis=1)).sum())


def extract_traditional_contour(im_pil, box):
    trad_contours = _contours_from_box(im_pil, tuple(float(v) for v in box))
    trad_contours = _filter_long_thin_contours(
        trad_contours,
        tuple(float(v) for v in box),
        min_area_ratio=0.02,
        max_aspect=8.0,
    )
    if not trad_contours:
        return None
    return np.asarray(max(trad_contours, key=polyline_length), dtype=np.float32)


def is_edge_hugging(pts, box, thr=3.0, frac=0.85):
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


def polygon_overlap_with_mask(pts, hq_mask, image_size):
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


def blade_overlap_for_contour(contour, blade_mask, image_size):
    if blade_mask is None or contour is None:
        return 0.0
    return polygon_overlap_with_mask(contour, blade_mask, image_size)


def blade_overlap_for_contour_v4(contour, blade_mask, image_shape, dilate_radius=9, roi_pad=24):
    if blade_mask is None or contour is None or len(contour) < 3:
        return 0.0
    h, w = blade_mask.shape[:2]
    base_overlap = polygon_overlap_with_mask(contour, blade_mask, (w, h))
    contour_mask = contour_to_full_mask(contour, image_shape)
    if contour_mask.max() == 0:
        return base_overlap
    dilated_mask = contour_mask
    if int(dilate_radius) > 0:
        k = int(dilate_radius) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dilated_mask = cv2.dilate(contour_mask.astype(np.uint8), kernel, iterations=1)
    dilated_area = float(np.count_nonzero(dilated_mask))
    dilated_overlap = float(np.count_nonzero((dilated_mask > 0) & (blade_mask > 0))) / max(1.0, dilated_area)
    bx0, by0, bx1, by1 = merge_box_with_contour(
        np.asarray(contour_bounds(contour), dtype=np.float32),
        contour,
        image_shape,
        pad=max(0, int(roi_pad)),
    )
    x0 = max(0, int(np.floor(bx0)))
    y0 = max(0, int(np.floor(by0)))
    x1 = min(w, int(np.ceil(bx1)))
    y1 = min(h, int(np.ceil(by1)))
    roi_overlap = 0.0
    if x1 > x0 and y1 > y0:
        roi = blade_mask[y0:y1, x0:x1]
        roi_overlap = float(np.count_nonzero(roi > 0)) / max(1.0, float(roi.size))
    return max(base_overlap, dilated_overlap, roi_overlap)


def should_fallback_to_hq(rejected_score, hq_score, pos_frac_thr, margin):
    if hq_score is None:
        return False
    if float(hq_score["pos_frac"]) < float(pos_frac_thr):
        return False
    rejected_pos = float(rejected_score["pos_frac"]) if rejected_score is not None else 0.0
    return float(hq_score["pos_frac"]) >= rejected_pos + float(margin)


def should_fallback_to_hq_relaxed(trad_score, hq_score, pos_frac_thr, margin, trad_max_pos_frac, hq_min_pos_frac):
    if should_fallback_to_hq(trad_score, hq_score, pos_frac_thr, margin):
        return True
    if trad_score is None or hq_score is None:
        return False
    trad_pos = float(trad_score.get("pos_frac", 0.0))
    hq_pos = float(hq_score.get("pos_frac", 0.0))
    return trad_pos <= float(trad_max_pos_frac) and hq_pos >= float(hq_min_pos_frac)


def should_force_hq_on_trad_with_blade(trad_score, hq_score, trad_max_pos_frac, hq_min_pos_frac, min_pos_gap):
    if trad_score is None or hq_score is None:
        return False
    trad_pos = float(trad_score.get("pos_frac", 0.0))
    hq_pos = float(hq_score.get("pos_frac", 0.0))
    return (
        trad_pos <= float(trad_max_pos_frac)
        and hq_pos >= float(hq_min_pos_frac)
        and (hq_pos - trad_pos) >= float(min_pos_gap)
    )


def should_fallback_to_hq_head_gate_relaxed(rejected_score, hq_score, pos_frac_thr, trad_max_pos_frac, hq_min_pos_frac, min_gap):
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


def shape_metrics(contour, box):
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


def contour_inclusion_ratio(inner_contour, outer_contour, sample_points=80):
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


def prefer_outer_contours(candidates, inclusion_thr=0.88, iou_gate=0.2):
    if not candidates:
        return candidates

    def area_of(candidate):
        return float(abs(cv2.contourArea(np.asarray(candidate["contour"], dtype=np.float32))))

    ordered = sorted(candidates, key=area_of, reverse=True)
    kept = []
    for cand in ordered:
        drop = False
        for existing in kept:
            if box_iou(cand["bbox"], existing["bbox"]) < float(iou_gate):
                continue
            if contour_inclusion_ratio(cand["contour"], existing["contour"]) >= float(inclusion_thr):
                drop = True
                break
        if not drop:
            kept.append(cand)
    return kept


def score_contour_with_head(contour, image_np, hq_mask_full, trad_mask_full, head, device, sample_count=32, point_prob_thr=0.55):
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


def is_contour_trusted_by_head(score_info, pos_frac_thr):
    if score_info is None:
        return False
    return float(score_info["pos_frac"]) >= float(pos_frac_thr)


def prepare_candidates_v3(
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
    min_solidity=0.0,
    min_area_ratio=0.0,
    score_low_thr=0.0,
    boundary_head=None,
    boundary_head_device="cuda",
    boundary_head_point_prob_thr=0.55,
    boundary_head_pos_frac_thr=0.55,
    boundary_head_fallback_margin=0.08,
    boundary_head_margin=None,
    boundary_head_sample_count=32,
    enable_post_refine=True,
    post_refine_open_iter=1,
    remove_blade_marks=False,
    blade_mask=None,
    build_blade_mark_mask=None,
    blade_mark_version="v2",
    blade_v2_overlap_thr=0.03,
    blade_v3_overlap_thr=0.08,
    blade_v4_overlap_thr=0.12,
    blade_evidence_overlap_thr=None,
    blade_evidence_margin=0.0,
    blade_evidence_dilate_radius=9,
    blade_evidence_roi_pad=24,
    blade_head_margin=None,
    blade_head_relaxed_trad_max=0.28,
    blade_head_relaxed_hq_min=0.60,
    blade_head_gate_relaxed=False,
    blade_head_gate_relaxed_trad_max=0.28,
    blade_head_gate_relaxed_hq_min=0.60,
    blade_head_gate_relaxed_min_gap=0.12,
    blade_trad_force_trad_max=0.20,
    blade_trad_force_hq_min=0.55,
    blade_trad_force_min_gap=0.15,
    blade_debug_records=None,
    candidate_debug_records=None,
    refiner_model=None,
    refiner_device="cuda",
    refiner_input_size=160,
    refiner_prob_thr=0.5,
    refiner_abs_pad=24,
    refiner_pad_ratio=0.10,
    trace_enabled=False,
    trace_log_path=None,
    **_ignored_kwargs,
):
    image_np_trad = np.array(im_pil_trad)
    predictor.set_image(image_np_trad)
    image_np_hq = np.array(im_pil_trad)
    if use_hq_sam:
        predictor.set_image(image_np_hq)
    w, h = im_pil_trad.size

    if boundary_head_margin is not None:
        boundary_head_fallback_margin = float(boundary_head_margin)
    blade_head_gate_relaxed = bool(
        blade_head_gate_relaxed
        or blade_head_gate_relaxed_trad_max is not None
        or blade_head_gate_relaxed_hq_min is not None
    )

    if blade_mask is None and remove_blade_marks and callable(build_blade_mark_mask):
        blade_mask = build_blade_mark_mask(image_np_orig)
        if blade_mask is not None and blade_mask.shape[:2] != image_np_orig.shape[:2]:
            blade_mask = cv2.resize(
                blade_mask.astype(np.uint8),
                (image_np_orig.shape[1], image_np_orig.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        if blade_mask is not None:
            blade_mask = (blade_mask > 0).astype(np.uint8)
            emit_trace(
                trace_enabled,
                trace_log_path,
                f"prepare:blade_mask pixels={int((blade_mask > 0).sum())} version={blade_mark_version}",
            )

    candidates = []
    for j in range(boxes.shape[0]):
        b = boxes[j]
        b_np = b.detach().cpu().numpy().astype(np.float32)
        s_j = float(soft_scores[j]) if soft_scores is not None and len(soft_scores) > j else 0.0
        emit_trace(trace_enabled, trace_log_path, f"prepare:box_start idx={j} score={s_j:.4f}")
        neigh_iou = 0.0
        if boxes.shape[0] > 1:
            neigh_iou = max([box_iou(b_np, boxes[k].detach().cpu().numpy()) for k in range(boxes.shape[0]) if k != j] + [0.0])
        x0, y0, x1, y1 = b_np.tolist()
        box_w = max(1.0, x1 - x0)
        box_h = max(1.0, y1 - y0)
        min_len_ratio = trad_min_len_ratio_low if neigh_iou >= float(overlap_iou_thr) else trad_min_len_ratio_high
        overlap_thr = trad_overlap_thr_low if neigh_iou >= float(overlap_iou_thr) else trad_overlap_thr_high
        trad_contour = extract_traditional_contour(im_pil_trad, b_np)
        hq_contour = None
        hq_mask = None
        if use_hq_sam:
            masks_hq, _, _ = predictor.predict(box=b_np, multimask_output=False)
            mhq = masks_hq[0].astype(np.uint8)
            cnts_hq, _ = cv2.findContours(mhq, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts_hq:
                cnt_hq = max(cnts_hq, key=cv2.contourArea)[:, 0, :]
                cnt_hq = np.stack([cnt_hq[:, 0] + x0, cnt_hq[:, 1] + y0], axis=1).astype(np.float32)
                hq_contour = cnt_hq
                hq_mask = mhq

        final_contour = None
        final_source = None
        final_status = "pending"
        hq_mask_full = contour_to_full_mask(hq_contour, image_np_orig.shape) if hq_contour is not None else None
        trad_mask_full = contour_to_full_mask(trad_contour, image_np_orig.shape) if trad_contour is not None else None
        trad_score = None
        hq_score = None
        if trad_contour is not None:
            trad_len_ratio = polyline_length(trad_contour) / (2.0 * (box_w + box_h))
            trad_overlap = polygon_overlap_with_mask(trad_contour, hq_mask, (w, h)) if hq_mask is not None else 0.0
            trad_edge = is_edge_hugging(trad_contour, b_np, thr=edge_dist_thr, frac=edge_frac_thr)
            trad_ok = (trad_len_ratio >= min_len_ratio) and (not trad_edge or trad_overlap >= overlap_thr)
            emit_trace(
                trace_enabled,
                trace_log_path,
                f"prepare:trad idx={j} ok={trad_ok} len_ratio={trad_len_ratio:.4f} overlap={trad_overlap:.4f} edge={int(trad_edge)}",
            )
            if trad_ok:
                final_contour = trad_contour
                final_source = "trad"
        if final_contour is None and hq_contour is not None:
            final_contour = hq_contour
            final_source = "hq"
            emit_trace(trace_enabled, trace_log_path, f"prepare:hq_selected idx={j}")
        trad_blade_overlap = 0.0
        hq_blade_overlap = 0.0
        has_blade_evidence = False
        prefer_hq_by_blade = False
        decision_note = ""
        if trad_contour is not None and boundary_head is not None and boundary_head_device is not None:
            trad_score = score_contour_with_head(
                trad_contour,
                image_np_orig,
                hq_mask_full,
                trad_mask_full,
                boundary_head,
                boundary_head_device,
                sample_count=boundary_head_sample_count,
                point_prob_thr=boundary_head_point_prob_thr,
            )
        if hq_contour is not None and boundary_head is not None and boundary_head_device is not None:
            hq_score = score_contour_with_head(
                hq_contour,
                image_np_orig,
                hq_mask_full,
                trad_mask_full,
                boundary_head,
                boundary_head_device,
                sample_count=boundary_head_sample_count,
                point_prob_thr=boundary_head_point_prob_thr,
            )
        if blade_mask is not None:
            if blade_mark_version == "v4_3" or blade_mark_version == "v4_2" or blade_mark_version == "v4_1" or blade_mark_version == "v4":
                trad_blade_overlap = blade_overlap_for_contour_v4(
                    trad_contour,
                    blade_mask,
                    image_np_orig.shape,
                    dilate_radius=blade_evidence_dilate_radius,
                    roi_pad=blade_evidence_roi_pad,
                ) if trad_contour is not None else 0.0
                hq_blade_overlap = blade_overlap_for_contour_v4(
                    hq_contour,
                    blade_mask,
                    image_np_orig.shape,
                    dilate_radius=blade_evidence_dilate_radius,
                    roi_pad=blade_evidence_roi_pad,
                ) if hq_contour is not None else 0.0
                blade_overlap_thr = float(blade_evidence_overlap_thr) if blade_evidence_overlap_thr is not None else float(blade_v4_overlap_thr)
            elif blade_mark_version == "v3_1" or blade_mark_version == "v3":
                trad_blade_overlap = blade_overlap_for_contour(trad_contour, blade_mask, (w, h)) if trad_contour is not None else 0.0
                hq_blade_overlap = blade_overlap_for_contour(hq_contour, blade_mask, (w, h)) if hq_contour is not None else 0.0
                blade_overlap_thr = float(blade_evidence_overlap_thr) if blade_evidence_overlap_thr is not None else float(blade_v3_overlap_thr)
            else:
                trad_blade_overlap = blade_overlap_for_contour(trad_contour, blade_mask, (w, h)) if trad_contour is not None else 0.0
                hq_blade_overlap = blade_overlap_for_contour(hq_contour, blade_mask, (w, h)) if hq_contour is not None else 0.0
                blade_overlap_thr = float(blade_evidence_overlap_thr) if blade_evidence_overlap_thr is not None else float(blade_v2_overlap_thr)
            has_blade_evidence = max(trad_blade_overlap, hq_blade_overlap) >= blade_overlap_thr
            prefer_hq_by_blade = (
                trad_contour is not None
                and hq_contour is not None
                and trad_blade_overlap >= blade_overlap_thr
                and hq_blade_overlap < max(1e-6, blade_overlap_thr * 0.5)
            )
            if prefer_hq_by_blade:
                force_hq = should_force_hq_on_trad_with_blade(
                    trad_score,
                    hq_score,
                    trad_max_pos_frac=blade_trad_force_trad_max,
                    hq_min_pos_frac=blade_trad_force_hq_min,
                    min_pos_gap=blade_trad_force_min_gap,
                )
                if force_hq:
                    final_contour = hq_contour
                    final_source = "hq"
                    decision_note = "blade_force_hq_on_trad"
                else:
                    decision_note = "blade_overlap_on_trad_but_hq_not_trusted"
        if final_contour is not None and boundary_head is not None and boundary_head_device is not None:
            current_score = trad_score if final_source == "trad" else hq_score
            trusted = is_contour_trusted_by_head(current_score, boundary_head_pos_frac_thr)
            if not trusted:
                fallback_hq = (
                    final_source != "hq"
                    and hq_contour is not None
                    and (
                        should_fallback_to_hq(
                            current_score,
                            hq_score,
                            boundary_head_pos_frac_thr,
                            boundary_head_fallback_margin,
                        )
                        or (
                            blade_head_gate_relaxed
                            and has_blade_evidence
                            and should_fallback_to_hq_head_gate_relaxed(
                                current_score,
                                hq_score,
                                boundary_head_pos_frac_thr,
                                blade_head_gate_relaxed_trad_max,
                                blade_head_gate_relaxed_hq_min,
                                blade_head_gate_relaxed_min_gap,
                            )
                        )
                    )
                )
                if fallback_hq:
                    final_contour = hq_contour
                    final_source = "hq"
                    decision_note = "head_gate_fallback_hq"
                else:
                    decision_note = "head_gate_block"
                    final_contour = None
                    final_source = "reject"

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
            emit_trace(trace_enabled, trace_log_path, f"prepare:box_drop idx={j} reason=no_final_contour")
            continue
        irregular = shape_metrics(final_contour, b_np)["circularity"] < 0.45 or is_edge_hugging(
            final_contour,
            b_np,
            thr=edge_dist_thr,
            frac=0.9,
        )
        post_refine_applied = False
        post_refine_kept = False
        post_refine_area_ratio = -1.0
        refiner_applied = False
        refiner_kept_original = False
        refiner_mask_foreground_pixels = -1
        contour_before_refine = np.asarray(final_contour, dtype=np.float32).copy()
        if enable_post_refine and irregular:
            post_refine_applied = True
            refine_box = merge_box_with_contour(b_np, final_contour, image_np_orig.shape, pad=6)
            final_contour = refine_contour_post(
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
        if refiner_model is not None:
            refiner_applied = True
            final_contour, refiner_info = refine_contour_with_model(
                image_np_orig=image_np_orig,
                base_box=b_np,
                final_contour=final_contour,
                hq_mask_full=hq_mask_full,
                trad_mask_full=trad_mask_full,
                refiner_model=refiner_model,
                refiner_device=refiner_device,
                refiner_input_size=refiner_input_size,
                refiner_prob_thr=refiner_prob_thr,
                refiner_abs_pad=refiner_abs_pad,
                refiner_pad_ratio=refiner_pad_ratio,
            )
            if refiner_info is not None:
                refiner_kept_original = bool(refiner_info.get("kept_original", False))
                refiner_mask_foreground_pixels = int(refiner_info.get("mask_foreground_pixels", -1))
        final_status = "kept"
        bx0, by0 = final_contour.min(axis=0)
        bx1, by1 = final_contour.max(axis=0)
        candidates.append(
            {
                "box_idx": j,
                "contour": final_contour,
                "bbox": (int(bx0), int(by0), int(bx1), int(by1)),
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
                    "refiner_applied": bool(refiner_applied),
                    "refiner_kept_original": bool(refiner_kept_original),
                    "refiner_mask_foreground_pixels": int(refiner_mask_foreground_pixels),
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
        emit_trace(
            trace_enabled,
            trace_log_path,
            f"prepare:box_done idx={j} bbox=({int(bx0)},{int(by0)},{int(bx1)},{int(by1)})",
        )
    return candidates
