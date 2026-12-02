import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from references.deploy.rtdetrv2_hqsam_infer import _select_best_hqsam_contour  # noqa: E402
from references.deploy.rtdetrv2_hqsam_infer_v2 import (  # noqa: E402
    _build_rtdetr_model,
    _build_sam,
    _list_images,
    _resolve_path,
)
from src.misc.detector_infer import run_detector_boxes  # noqa: E402
from src.misc.detector_infer import run_detector_boxes_merged  # noqa: E402


def _boxes_after_threshold_and_softnms(
    model,
    image_pil,
    device,
    score_thr,
    soft_nms_sigma,
    soft_nms_score_thr,
    detector_proposal_mode="full",
    tile_size=1536,
    tile_stride=1024,
):
    if detector_proposal_mode == "merged":
        return run_detector_boxes_merged(
            model=model,
            image_pil=image_pil,
            device=device,
            score_thr=score_thr,
            soft_nms_sigma=soft_nms_sigma,
            soft_nms_score_thr=soft_nms_score_thr,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
    return run_detector_boxes(
        model=model,
        image_pil=image_pil,
        device=device,
        score_thr=score_thr,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_score_thr=soft_nms_score_thr,
    )


def _load_gt_instances(label_path, image_shape):
    h, w = image_shape[:2]
    instances = []
    if not label_path.exists():
        return instances
    for line_idx, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            class_id = int(float(parts[0]))
            coords = np.asarray([float(v) for v in parts[1:]], dtype=np.float32)
        except ValueError:
            continue
        if coords.size < 6 or coords.size % 2 != 0:
            continue
        pts = coords.reshape(-1, 2)
        pts[:, 0] *= float(w)
        pts[:, 1] *= float(h)
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(w - 1))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(h - 1))
        contour = pts.astype(np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [contour], 255)
        area = int((mask > 0).sum())
        if area <= 0:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        instances.append(
            {
                "instance_idx": len(instances),
                "line_idx": int(line_idx),
                "class_id": int(class_id),
                "mask": mask,
                "area": area,
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
            }
        )
    return instances


def _extract_final_mask_from_overlay(image_path, result_path, black_thr, diff_thr, min_component_area):
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    result_bgr = cv2.imread(str(result_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"cannot read image: {image_path}")
    if result_bgr is None:
        raise RuntimeError(f"cannot read result: {result_path}")
    if image_bgr.shape != result_bgr.shape:
        result_bgr = cv2.resize(result_bgr, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)

    diff = np.abs(result_bgr.astype(np.int16) - image_bgr.astype(np.int16)).max(axis=2)
    black_line = (
        (result_bgr[:, :, 0] <= int(black_thr))
        & (result_bgr[:, :, 1] <= int(black_thr))
        & (result_bgr[:, :, 2] <= int(black_thr))
        & (diff >= int(diff_thr))
    )
    line_mask = (black_line.astype(np.uint8) * 255)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    line_mask = cv2.morphologyEx(line_mask, cv2.MORPH_CLOSE, ker, iterations=1)
    line_mask = cv2.dilate(line_mask, ker, iterations=1)

    contours, _ = cv2.findContours(line_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros(line_mask.shape, dtype=np.uint8)
    for contour in contours:
        if cv2.contourArea(contour) < float(min_component_area):
            continue
        cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    return filled


def _load_final_mask(result_dir, stem, image_path, result_path, black_thr, diff_thr, min_component_area):
    raw_mask_path = Path(result_dir) / f"{stem}_final_mask.png"
    if raw_mask_path.exists():
        final_mask = cv2.imread(str(raw_mask_path), cv2.IMREAD_GRAYSCALE)
        if final_mask is None:
            raise RuntimeError(f"cannot read final mask: {raw_mask_path}")
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"cannot read image: {image_path}")
        if final_mask.shape != image_bgr.shape[:2]:
            final_mask = cv2.resize(final_mask, (image_bgr.shape[1], image_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        return ((final_mask > 0).astype(np.uint8) * 255)
    return _extract_final_mask_from_overlay(
        image_path=image_path,
        result_path=result_path,
        black_thr=black_thr,
        diff_thr=diff_thr,
        min_component_area=min_component_area,
    )


def _connected_components(mask, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    components = []
    for comp_id in range(1, int(n)):
        area = int(stats[comp_id, cv2.CC_STAT_AREA])
        if area < int(min_area):
            continue
        x = int(stats[comp_id, cv2.CC_STAT_LEFT])
        y = int(stats[comp_id, cv2.CC_STAT_TOP])
        w = int(stats[comp_id, cv2.CC_STAT_WIDTH])
        h = int(stats[comp_id, cv2.CC_STAT_HEIGHT])
        comp_mask = np.zeros(mask.shape, dtype=np.uint8)
        comp_mask[labels == comp_id] = 255
        components.append(
            {
                "component_idx": len(components),
                "mask": comp_mask,
                "area": area,
                "bbox": [x, y, x + w, y + h],
            }
        )
    return components


def _mask_iou(mask_a, mask_b, bbox_a=None, bbox_b=None):
    if bbox_a is not None and bbox_b is not None:
        ax0, ay0, ax1, ay1 = [int(v) for v in bbox_a]
        bx0, by0, bx1, by1 = [int(v) for v in bbox_b]
        x0 = max(ax0, bx0)
        y0 = max(ay0, by0)
        x1 = min(ax1, bx1)
        y1 = min(ay1, by1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        region_a = mask_a[y0:y1, x0:x1]
        region_b = mask_b[y0:y1, x0:x1]
    else:
        region_a = mask_a
        region_b = mask_b
    inter = int(np.logical_and(region_a > 0, region_b > 0).sum())
    if inter <= 0:
        return 0.0
    union = int(np.logical_or(region_a > 0, region_b > 0).sum())
    return float(inter) / float(max(1, union))


def _box_cover(gt_bbox, pred_box):
    gx0, gy0, gx1, gy1 = [float(v) for v in gt_bbox]
    px0, py0, px1, py1 = [float(v) for v in pred_box]
    ix0 = max(gx0, px0)
    iy0 = max(gy0, py0)
    ix1 = min(gx1, px1)
    iy1 = min(gy1, py1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    gt_area = max(1.0, (gx1 - gx0) * (gy1 - gy0))
    return float(inter) / float(gt_area)


def _best_component_iou(mask, components, bbox=None):
    best_iou = 0.0
    best_idx = -1
    for comp in components:
        iou = _mask_iou(mask, comp["mask"], bbox_a=bbox, bbox_b=comp["bbox"])
        if iou > best_iou:
            best_iou = iou
            best_idx = int(comp["component_idx"])
    return float(best_iou), int(best_idx)


def _dump_hqsam_ref_mask(
    model,
    predictor,
    image_path,
    device,
    score_thr,
    soft_nms_sigma,
    soft_nms_score_thr,
    detector_proposal_mode="full",
    tile_size=1536,
    tile_stride=1024,
):
    image_pil = Image.open(image_path).convert("RGB")
    image_np = np.array(image_pil)
    h, w = image_np.shape[:2]
    mask_union = np.zeros((h, w), dtype=np.uint8)
    boxes = _boxes_after_threshold_and_softnms(
        model=model,
        image_pil=image_pil,
        device=device,
        score_thr=score_thr,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_score_thr=soft_nms_score_thr,
        detector_proposal_mode=detector_proposal_mode,
        tile_size=tile_size,
        tile_stride=tile_stride,
    )
    if boxes.shape[0] > 0:
        predictor.set_image(image_np)
        for box in boxes:
            masks, _, _ = predictor.predict(box=box, multimask_output=True)
            _, hq_mask = _select_best_hqsam_contour(masks, box, conservative_boundary=False)
            if hq_mask is None:
                continue
            mask_union[hq_mask.astype(bool)] = 255
    return mask_union, boxes


def _summarize_counts(counter):
    total_gt = int(counter.get("gt_total", 0))
    total_pred = int(counter.get("pred_total", 0))
    summary = dict(counter)
    if total_gt > 0:
        summary["gt_category_ratio"] = {
            "matched_good": float(counter.get("matched_good", 0)) / float(total_gt),
            "missed_detection": float(counter.get("missed_detection", 0)) / float(total_gt),
            "candidate_quality_issue": float(counter.get("candidate_quality_issue", 0)) / float(total_gt),
            "final_decision_issue": float(counter.get("final_decision_issue", 0)) / float(total_gt),
        }
    if total_pred > 0:
        summary["pred_category_ratio"] = {
            "unmatched_prediction": float(counter.get("unmatched_prediction", 0)) / float(total_pred),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="按检测/候选/最终决策三层口径拆解分割误差")
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True)
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--label-dir", type=str, required=True)
    parser.add_argument("--result-dir", type=str, required=True)
    parser.add_argument("--report-dir", type=str, required=True)
    parser.add_argument("--hq-sam-checkpoint", type=str, required=True)
    parser.add_argument("--hq-sam-model-type", type=str, default="vit_h")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--score-thr", type=float, default=0.6)
    parser.add_argument("--soft-nms-sigma", type=float, default=0.5)
    parser.add_argument("--soft-nms-score-thr", type=float, default=0.16)
    parser.add_argument(
        "--detector-proposal-mode",
        type=str,
        default="full",
        choices=["full", "merged"],
    )
    parser.add_argument("--tile-size", type=int, default=1536)
    parser.add_argument("--tile-stride", type=int, default=1024)
    parser.add_argument("--box-cover-thr", type=float, default=0.50)
    parser.add_argument("--ref-iou-thr", type=float, default=0.30)
    parser.add_argument("--final-iou-thr", type=float, default=0.30)
    parser.add_argument("--fp-iou-thr", type=float, default=0.10)
    parser.add_argument("--overlay-black-thr", type=int, default=72)
    parser.add_argument("--overlay-diff-thr", type=int, default=25)
    parser.add_argument("--component-min-area", type=int, default=20)
    parser.add_argument("--cache-ref-mask-dir", type=str, default="")
    parser.add_argument("--save-final-mask-dir", type=str, default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--end-index", type=int, default=0)
    args = parser.parse_args()

    config_path = _resolve_path(args.config, "config")
    resume_path = _resolve_path(args.resume, "resume")
    image_dir = _resolve_path(args.image_dir, "image_dir")
    label_dir = _resolve_path(args.label_dir, "label_dir")
    result_dir = _resolve_path(args.result_dir, "result_dir")
    report_dir = _resolve_path(args.report_dir, "report_dir", allow_missing=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    cache_ref_mask_dir = _resolve_path(args.cache_ref_mask_dir, "cache_ref_mask_dir", allow_missing=True) if args.cache_ref_mask_dir else None
    if cache_ref_mask_dir is not None:
        cache_ref_mask_dir.mkdir(parents=True, exist_ok=True)
    save_final_mask_dir = _resolve_path(args.save_final_mask_dir, "save_final_mask_dir", allow_missing=True) if args.save_final_mask_dir else None
    if save_final_mask_dir is not None:
        save_final_mask_dir.mkdir(parents=True, exist_ok=True)

    image_paths = {p.stem: p for p in _list_images(image_dir)}
    result_paths = {p.name.replace("_hqsam_contours.jpg", ""): p for p in result_dir.glob("*_hqsam_contours.jpg")}
    stems = sorted(set(image_paths.keys()) & set(result_paths.keys()))
    start_idx = max(1, int(args.start_index))
    end_idx = int(args.end_index) if int(args.end_index) > 0 else len(stems)
    stems = stems[start_idx - 1 : end_idx]
    if args.limit > 0:
        stems = stems[: int(args.limit)]
    if not stems:
        raise RuntimeError("no common stems between image-dir and result-dir")

    device = torch.device(args.device)
    model = _build_rtdetr_model(config_path, resume_path, device)
    predictor = _build_sam(args.hq_sam_checkpoint, args.hq_sam_model_type, device)

    counter = {
        "image_total": len(stems),
        "gt_total": 0,
        "pred_total": 0,
        "matched_good": 0,
        "missed_detection": 0,
        "candidate_quality_issue": 0,
        "final_decision_issue": 0,
        "unmatched_prediction": 0,
    }
    instance_rows = []
    image_rows = []

    for idx, stem in enumerate(stems, start=1):
        image_path = image_paths[stem]
        result_path = result_paths[stem]
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"cannot read image: {image_path}")
        gt_instances = _load_gt_instances(label_dir / f"{stem}.txt", image_bgr.shape)
        final_mask = _load_final_mask(
            result_dir=result_dir,
            stem=stem,
            image_path=image_path,
            result_path=result_path,
            black_thr=args.overlay_black_thr,
            diff_thr=args.overlay_diff_thr,
            min_component_area=args.component_min_area,
        )
        if save_final_mask_dir is not None:
            cv2.imwrite(str(save_final_mask_dir / f"{stem}_final_mask.png"), final_mask)

        ref_mask_path = cache_ref_mask_dir / f"{stem}_ref_mask.png" if cache_ref_mask_dir is not None else None
        if ref_mask_path is not None and ref_mask_path.exists():
            ref_mask = cv2.imread(str(ref_mask_path), cv2.IMREAD_GRAYSCALE)
            if ref_mask is None:
                ref_mask, boxes = _dump_hqsam_ref_mask(
                    model=model,
                    predictor=predictor,
                    image_path=image_path,
                    device=device,
                    score_thr=args.score_thr,
                    soft_nms_sigma=args.soft_nms_sigma,
                    soft_nms_score_thr=args.soft_nms_score_thr,
                    detector_proposal_mode=args.detector_proposal_mode,
                    tile_size=args.tile_size,
                    tile_stride=args.tile_stride,
                )
                cv2.imwrite(str(ref_mask_path), ref_mask)
            else:
                boxes = _boxes_after_threshold_and_softnms(
                    model=model,
                    image_pil=Image.open(image_path).convert("RGB"),
                    device=device,
                    score_thr=args.score_thr,
                    soft_nms_sigma=args.soft_nms_sigma,
                    soft_nms_score_thr=args.soft_nms_score_thr,
                    detector_proposal_mode=args.detector_proposal_mode,
                    tile_size=args.tile_size,
                    tile_stride=args.tile_stride,
                )
        else:
            ref_mask, boxes = _dump_hqsam_ref_mask(
                model=model,
                predictor=predictor,
                image_path=image_path,
                device=device,
                score_thr=args.score_thr,
                soft_nms_sigma=args.soft_nms_sigma,
                soft_nms_score_thr=args.soft_nms_score_thr,
                detector_proposal_mode=args.detector_proposal_mode,
                tile_size=args.tile_size,
                tile_stride=args.tile_stride,
            )
            if ref_mask_path is not None:
                cv2.imwrite(str(ref_mask_path), ref_mask)

        final_components = _connected_components(final_mask, min_area=args.component_min_area)
        ref_components = _connected_components(ref_mask, min_area=args.component_min_area)
        counter["gt_total"] += len(gt_instances)
        counter["pred_total"] += len(final_components)

        image_counter = {
            "matched_good": 0,
            "missed_detection": 0,
            "candidate_quality_issue": 0,
            "final_decision_issue": 0,
        }

        for gt in gt_instances:
            max_box_cover = 0.0
            for box in boxes:
                max_box_cover = max(max_box_cover, _box_cover(gt["bbox"], box))
            final_iou, final_comp_idx = _best_component_iou(gt["mask"], final_components, bbox=gt["bbox"])
            ref_iou, ref_comp_idx = _best_component_iou(gt["mask"], ref_components, bbox=gt["bbox"])

            if max_box_cover < float(args.box_cover_thr):
                category = "missed_detection"
            elif ref_iou < float(args.ref_iou_thr):
                category = "candidate_quality_issue"
            elif final_iou < float(args.final_iou_thr):
                category = "final_decision_issue"
            else:
                category = "matched_good"

            counter[category] += 1
            image_counter[category] += 1
            instance_rows.append(
                {
                    "image_stem": stem,
                    "instance_idx": int(gt["instance_idx"]),
                    "class_id": int(gt["class_id"]),
                    "gt_area": int(gt["area"]),
                    "gt_bbox": gt["bbox"],
                    "max_box_cover": float(max_box_cover),
                    "ref_best_iou": float(ref_iou),
                    "final_best_iou": float(final_iou),
                    "ref_component_idx": int(ref_comp_idx),
                    "final_component_idx": int(final_comp_idx),
                    "category": category,
                }
            )

        for comp in final_components:
            best_gt_iou = 0.0
            best_gt_idx = -1
            for gt in gt_instances:
                iou = _mask_iou(comp["mask"], gt["mask"], bbox_a=comp["bbox"], bbox_b=gt["bbox"])
                if iou > best_gt_iou:
                    best_gt_iou = iou
                    best_gt_idx = int(gt["instance_idx"])
            if best_gt_iou < float(args.fp_iou_thr):
                counter["unmatched_prediction"] += 1

        image_rows.append(
            {
                "image_stem": stem,
                "gt_count": len(gt_instances),
                "pred_component_count": len(final_components),
                "ref_component_count": len(ref_components),
                "det_box_count": int(boxes.shape[0]),
                **image_counter,
            }
        )
        print(
            f"[{idx}/{len(stems)}] {stem} "
            f"gt={len(gt_instances)} pred={len(final_components)} det_boxes={int(boxes.shape[0])} "
            f"miss={image_counter['missed_detection']} cand={image_counter['candidate_quality_issue']} "
            f"decision={image_counter['final_decision_issue']}"
        )

    summary = _summarize_counts(counter)
    summary["start_index"] = int(start_idx)
    summary["end_index"] = int(end_idx)
    (report_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (report_dir / "per_image.json").write_text(json.dumps(image_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (report_dir / "per_instance.jsonl").open("w", encoding="utf-8") as f:
        for row in instance_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"done. report_dir={report_dir}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
