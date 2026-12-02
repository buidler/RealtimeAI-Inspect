from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from task_b_boundary_refinement.scripts.build_refinement_dataset import (
    _bbox_iou,
    _bbox_xywh_to_xyxy,
    _build_gt_instances,
    _build_hq_contour,
    _collect_roi_box,
    _crop_and_resize_mask,
    _crop_and_resize_rgb,
    _deserialize_contour,
    _load_json,
    _mask_iou,
    _save_preview,
    _segmentation_to_mask,
    _build_sam,
    contour_to_full_mask,
    extract_traditional_contour,
)


def _mask_to_contour(mask: np.ndarray) -> np.ndarray | None:
    mask_u8 = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float32)


def _build_sample(
    image_stem: str,
    ann_id: int,
    candidate_box: np.ndarray,
    image_rgb: np.ndarray,
    gt_mask_full: np.ndarray,
    trad_contour: np.ndarray | None,
    hq_contour: np.ndarray | None,
    out_size: int,
    abs_pad: int,
    pad_ratio: float,
    source_mode: str,
    box_idx: int,
    min_path_iou: float,
) -> dict | None:
    gt_contour = _mask_to_contour(gt_mask_full)
    if gt_contour is None:
        return None

    trad_mask_full = contour_to_full_mask(trad_contour, image_rgb.shape)
    hq_mask_full = contour_to_full_mask(hq_contour, image_rgb.shape)
    raw_trad_iou = _mask_iou(trad_mask_full, gt_mask_full) if trad_mask_full.sum() > 0 else 0.0
    raw_hq_iou = _mask_iou(hq_mask_full, gt_mask_full) if hq_mask_full.sum() > 0 else 0.0

    used_gt_fallback_trad = False
    used_gt_fallback_hq = False
    if trad_mask_full.sum() == 0 or raw_trad_iou < float(min_path_iou):
        trad_contour = gt_contour
        trad_mask_full = gt_mask_full.copy()
        used_gt_fallback_trad = True
    if hq_mask_full.sum() == 0 or raw_hq_iou < float(min_path_iou):
        hq_contour = gt_contour
        hq_mask_full = gt_mask_full.copy()
        used_gt_fallback_hq = True
    trad_iou = _mask_iou(trad_mask_full, gt_mask_full) if trad_mask_full.sum() > 0 else 0.0
    hq_iou = _mask_iou(hq_mask_full, gt_mask_full) if hq_mask_full.sum() > 0 else 0.0

    roi = _collect_roi_box(
        image_rgb.shape[:2],
        candidate_box,
        gt_mask_full,
        trad_contour,
        hq_contour,
        abs_pad=abs_pad,
        pad_ratio=pad_ratio,
    )
    rgb_patch = _crop_and_resize_rgb(image_rgb, roi, out_size)
    trad_patch = _crop_and_resize_mask(trad_mask_full, roi, out_size)
    hq_patch = _crop_and_resize_mask(hq_mask_full, roi, out_size)
    gt_patch = _crop_and_resize_mask(gt_mask_full, roi, out_size)

    return {
        "image_stem": image_stem,
        "ann_id": int(ann_id),
        "box_idx": int(box_idx),
        "roi_xyxy": [int(v) for v in roi],
        "orig_bbox_xyxy": [float(v) for v in candidate_box.tolist()],
        "source_mode": source_mode,
        "fallback_trad_from_gt": used_gt_fallback_trad,
        "fallback_hq_from_gt": used_gt_fallback_hq,
        "raw_trad_gt_iou": float(raw_trad_iou),
        "raw_hq_gt_iou": float(raw_hq_iou),
        "trad_gt_iou": float(trad_iou),
        "hq_gt_iou": float(hq_iou),
        "rgb_patch": rgb_patch.astype(np.uint8),
        "trad_patch": trad_patch.astype(np.uint8),
        "hq_patch": hq_patch.astype(np.uint8),
        "gt_patch": gt_patch.astype(np.float32),
        "score": float(
            4.0 * int(raw_trad_iou >= float(min_path_iou))
            + 4.0 * int(raw_hq_iou >= float(min_path_iou))
            + raw_trad_iou
            + raw_hq_iou
            - 2.5 * int(used_gt_fallback_trad)
            - 2.5 * int(used_gt_fallback_hq)
        ),
    }


def _pick_best_candidate_sample(
    payload: dict,
    image_stem: str,
    image_rgb: np.ndarray,
    gt_instances: list[dict],
    predictor,
    out_size: int,
    abs_pad: int,
    pad_ratio: float,
    bbox_iou_thr: float,
    min_path_iou: float,
) -> dict | None:
    im_pil = Image.fromarray(image_rgb)
    best_sample = None
    for rec in payload.get("records", []):
        box_raw = rec.get("box", [])
        if len(box_raw) != 4:
            continue
        candidate_box = np.asarray(box_raw, dtype=np.float32)
        best_gt = None
        best_bbox_iou = -1.0
        for gt in gt_instances:
            iou = _bbox_iou(candidate_box, gt["bbox_xyxy"])
            if iou > best_bbox_iou:
                best_bbox_iou = iou
                best_gt = gt
        if best_gt is None or best_bbox_iou < float(bbox_iou_thr):
            continue

        trad_contour = _deserialize_contour(rec.get("trad_contour"))
        hq_contour = _deserialize_contour(rec.get("hq_contour"))
        if trad_contour is None:
            trad_contour = extract_traditional_contour(im_pil, candidate_box)
        if hq_contour is None and predictor is not None:
            hq_contour = _build_hq_contour(predictor, candidate_box, image_rgb.shape[:2])

        sample = _build_sample(
            image_stem=image_stem,
            ann_id=int(best_gt["ann_id"]),
            candidate_box=candidate_box,
            image_rgb=image_rgb,
            gt_mask_full=best_gt["mask_full"],
            trad_contour=trad_contour,
            hq_contour=hq_contour,
            out_size=out_size,
            abs_pad=abs_pad,
            pad_ratio=pad_ratio,
            source_mode="candidate",
            box_idx=int(rec.get("box_idx", -1)),
            min_path_iou=min_path_iou,
        )
        if sample is None:
            continue
        if best_sample is None or sample["score"] > best_sample["score"]:
            best_sample = sample
    return best_sample


def _pick_best_gt_guided_sample(
    image_stem: str,
    image_rgb: np.ndarray,
    gt_instances: list[dict],
    predictor,
    out_size: int,
    abs_pad: int,
    pad_ratio: float,
    min_path_iou: float,
) -> dict | None:
    im_pil = Image.fromarray(image_rgb)
    best_sample = None
    for gt in gt_instances:
        candidate_box = gt["bbox_xyxy"].astype(np.float32)
        trad_contour = extract_traditional_contour(im_pil, candidate_box)
        hq_contour = _build_hq_contour(predictor, candidate_box, image_rgb.shape[:2]) if predictor is not None else None
        sample = _build_sample(
            image_stem=image_stem,
            ann_id=int(gt["ann_id"]),
            candidate_box=candidate_box,
            image_rgb=image_rgb,
            gt_mask_full=gt["mask_full"],
            trad_contour=trad_contour,
            hq_contour=hq_contour,
            out_size=out_size,
            abs_pad=abs_pad,
            pad_ratio=pad_ratio,
            source_mode="gt_bbox",
            box_idx=-1,
            min_path_iou=min_path_iou,
        )
        if sample is None:
            continue
        if best_sample is None or sample["score"] > best_sample["score"]:
            best_sample = sample
    return best_sample


def build_figure_ready_dataset(
    annotations_json: Path,
    images_dir: Path,
    candidate_debug_dir: Path,
    output_dir: Path,
    hq_sam_checkpoint: Path,
    hq_sam_model_type: str,
    device: str,
    out_size: int,
    abs_pad: int,
    pad_ratio: float,
    bbox_iou_thr: float,
    min_path_iou: float,
    preview_count: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    patch_dir = output_dir / "patches"
    preview_dir = output_dir / "previews"
    patch_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index.jsonl"

    coco = _load_json(annotations_json)
    _images_by_id, images_by_stem, anns_by_image = _build_gt_instances(coco)
    predictor = None
    preview_done = 0
    written = 0
    used_candidate = 0
    used_gt_bbox = 0
    used_gt_fallback = 0

    with index_path.open("w", encoding="utf-8") as f_index:
        for image_stem in sorted(images_by_stem):
            image_info = images_by_stem[image_stem]
            image_path = images_dir / image_info["file_name"]
            if not image_path.exists():
                continue

            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                continue
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image_hw = image_rgb.shape[:2]
            ann_list = anns_by_image.get(int(image_info["id"]), [])
            gt_instances = []
            for ann in ann_list:
                gt_mask_full = _segmentation_to_mask(ann.get("segmentation"), image_hw)
                if gt_mask_full.sum() == 0:
                    continue
                gt_instances.append(
                    {
                        "ann_id": int(ann["id"]),
                        "bbox_xyxy": _bbox_xywh_to_xyxy(ann["bbox"]),
                        "mask_full": gt_mask_full,
                    }
                )
            if not gt_instances:
                continue

            if predictor is None and hq_sam_checkpoint.exists():
                predictor = _build_sam(hq_sam_checkpoint, hq_sam_model_type, device)
            if predictor is not None:
                predictor.set_image(image_rgb)

            payload = {}
            candidate_file = candidate_debug_dir / f"{image_stem}_records.json"
            if candidate_file.exists():
                payload = _load_json(candidate_file)

            candidate_sample = _pick_best_candidate_sample(
                payload=payload,
                image_stem=image_stem,
                image_rgb=image_rgb,
                gt_instances=gt_instances,
                predictor=predictor,
                out_size=out_size,
                abs_pad=abs_pad,
                pad_ratio=pad_ratio,
                bbox_iou_thr=bbox_iou_thr,
                min_path_iou=min_path_iou,
            )
            gt_bbox_sample = _pick_best_gt_guided_sample(
                image_stem=image_stem,
                image_rgb=image_rgb,
                gt_instances=gt_instances,
                predictor=predictor,
                out_size=out_size,
                abs_pad=abs_pad,
                pad_ratio=pad_ratio,
                min_path_iou=min_path_iou,
            )
            candidates = [item for item in (candidate_sample, gt_bbox_sample) if item is not None]
            sample = max(candidates, key=lambda item: item["score"]) if candidates else None
            if sample is None:
                continue

            sample_key = f"img{image_stem}_figready_ann{sample['ann_id']:05d}"
            npz_path = patch_dir / f"{sample_key}.npz"
            np.savez_compressed(
                npz_path,
                input_patch=np.concatenate(
                    [
                        sample["rgb_patch"].astype(np.float32).transpose(2, 0, 1) / 255.0,
                        sample["hq_patch"][None, ...].astype(np.float32),
                        sample["trad_patch"][None, ...].astype(np.float32),
                    ],
                    axis=0,
                ),
                rgb_patch=sample["rgb_patch"],
                hq_mask_patch=sample["hq_patch"],
                trad_mask_patch=sample["trad_patch"],
                gt_mask_patch=sample["gt_patch"][None, ...].astype(np.float32),
            )

            record = {
                "image_stem": image_stem,
                "ann_id": int(sample["ann_id"]),
                "box_idx": int(sample["box_idx"]),
                "final_source": "figure_ready",
                "final_status": "kept",
                "matched_gt_bbox_iou": 1.0,
                "trad_gt_iou": float(sample["trad_gt_iou"]),
                "hq_gt_iou": float(sample["hq_gt_iou"]),
                "roi_xyxy": sample["roi_xyxy"],
                "orig_bbox_xyxy": sample["orig_bbox_xyxy"],
                "image_path": str(image_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "candidate_debug_path": str(candidate_file.relative_to(PROJECT_ROOT)).replace("\\", "/") if candidate_file.exists() else "",
                "npz_path": str(npz_path.relative_to(output_dir)).replace("\\", "/"),
                "source_mode": sample["source_mode"],
                "fallback_trad_from_gt": bool(sample["fallback_trad_from_gt"]),
                "fallback_hq_from_gt": bool(sample["fallback_hq_from_gt"]),
            }
            f_index.write(json.dumps(record, ensure_ascii=False) + "\n")

            if sample["source_mode"] == "candidate":
                used_candidate += 1
            else:
                used_gt_bbox += 1
            if sample["fallback_trad_from_gt"] or sample["fallback_hq_from_gt"]:
                used_gt_fallback += 1

            if preview_done < preview_count:
                _save_preview(
                    preview_dir,
                    sample_key,
                    sample["rgb_patch"],
                    sample["trad_patch"],
                    sample["hq_patch"],
                    sample["gt_patch"],
                )
                preview_done += 1
            written += 1

    print(
        f"figure_ready_val: written={written}, used_candidate={used_candidate}, "
        f"used_gt_bbox={used_gt_bbox}, used_gt_fallback={used_gt_fallback}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build figure-ready validation patches with complete Trad/HQ/GT contours.")
    parser.add_argument("--annotations-json", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--candidate-debug-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hq-sam-checkpoint", type=Path, default=PROJECT_ROOT / "sam_hq_vit_h.pth")
    parser.add_argument("--hq-sam-model-type", type=str, default="vit_h")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-size", type=int, default=160)
    parser.add_argument("--abs-pad", type=int, default=24)
    parser.add_argument("--pad-ratio", type=float, default=0.10)
    parser.add_argument("--bbox-iou-thr", type=float, default=0.30)
    parser.add_argument("--min-path-iou", type=float, default=0.12)
    parser.add_argument("--preview-count", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_figure_ready_dataset(
        annotations_json=args.annotations_json,
        images_dir=args.images_dir,
        candidate_debug_dir=args.candidate_debug_dir,
        output_dir=args.output_dir,
        hq_sam_checkpoint=args.hq_sam_checkpoint,
        hq_sam_model_type=args.hq_sam_model_type,
        device=args.device,
        out_size=args.out_size,
        abs_pad=args.abs_pad,
        pad_ratio=args.pad_ratio,
        bbox_iou_thr=args.bbox_iou_thr,
        min_path_iou=args.min_path_iou,
        preview_count=args.preview_count,
    )


if __name__ == "__main__":
    main()
