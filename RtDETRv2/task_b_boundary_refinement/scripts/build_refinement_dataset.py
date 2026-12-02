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

from src.misc.candidate_selection import extract_traditional_contour  # noqa: E402
from src.misc.contour_post_refine import contour_bounds, contour_to_full_mask  # noqa: E402
from tools.interactive_dump_boundary_patches import _build_sam  # noqa: E402


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _segmentation_to_mask(segmentation, image_hw: tuple[int, int]) -> np.ndarray:
    h, w = image_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    if not segmentation:
        return mask
    polygons = []
    if isinstance(segmentation, list):
        for poly in segmentation:
            if not poly or len(poly) < 6:
                continue
            arr = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            polygons.append(np.round(arr).astype(np.int32))
    if polygons:
        cv2.fillPoly(mask, polygons, 1)
    return mask


def _bbox_xywh_to_xyxy(bbox_xywh) -> np.ndarray:
    x, y, w, h = [float(v) for v in bbox_xywh]
    return np.asarray([x, y, x + w, y + h], dtype=np.float32)


def _mask_bbox(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(mask > 0)
    if xs.size == 0 or ys.size == 0:
        return None
    return np.asarray([float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0], dtype=np.float32)


def _bbox_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax0, ay0, ax1, ay1 = [float(v) for v in box_a]
    bx0, by0, bx1, by1 = [float(v) for v in box_b]
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def _deserialize_contour(raw) -> np.ndarray | None:
    if raw is None:
        return None
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] != 2:
        return None
    return arr


def _collect_roi_box(
    image_hw: tuple[int, int],
    base_box: np.ndarray,
    gt_mask: np.ndarray,
    trad_contour: np.ndarray | None,
    hq_contour: np.ndarray | None,
    abs_pad: int,
    pad_ratio: float,
) -> tuple[int, int, int, int]:
    h, w = image_hw
    boxes = [base_box.astype(np.float32)]
    gt_box = _mask_bbox(gt_mask)
    if gt_box is not None:
        boxes.append(gt_box)
    for contour in (trad_contour, hq_contour):
        cb = contour_bounds(contour)
        if cb is not None:
            boxes.append(np.asarray(cb, dtype=np.float32))
    merged = np.vstack(boxes)
    x0 = float(np.min(merged[:, 0]))
    y0 = float(np.min(merged[:, 1]))
    x1 = float(np.max(merged[:, 2]))
    y1 = float(np.max(merged[:, 3]))
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    pad = max(int(abs_pad), int(round(max(bw, bh) * float(pad_ratio))))
    x0 = max(0, int(np.floor(x0)) - pad)
    y0 = max(0, int(np.floor(y0)) - pad)
    x1 = min(w, int(np.ceil(x1)) + pad)
    y1 = min(h, int(np.ceil(y1)) + pad)
    return x0, y0, x1, y1


def _crop_and_resize_rgb(img: np.ndarray, roi: tuple[int, int, int, int], out_size: int) -> np.ndarray:
    x0, y0, x1, y1 = roi
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        raise ValueError(f"empty rgb crop for roi={roi}")
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA).astype(np.uint8)


def _crop_and_resize_mask(mask: np.ndarray, roi: tuple[int, int, int, int], out_size: int) -> np.ndarray:
    x0, y0, x1, y1 = roi
    crop = mask[y0:y1, x0:x1]
    if crop.size == 0:
        raise ValueError(f"empty mask crop for roi={roi}")
    resized = cv2.resize(crop.astype(np.uint8), (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    return (resized > 0).astype(np.uint8)


def _build_hq_contour(predictor, bbox_xyxy: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray | None:
    if predictor is None:
        return None
    masks, _, _ = predictor.predict(box=bbox_xyxy.astype(np.float32), multimask_output=False)
    if masks is None or len(masks) == 0:
        return None
    mhq = masks[0].astype(np.uint8)
    cnts, _ = cv2.findContours(mhq, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    h, w = image_shape
    cnt[:, 0] = np.clip(cnt[:, 0], 0, w - 1)
    cnt[:, 1] = np.clip(cnt[:, 1], 0, h - 1)
    return cnt


def _save_preview(
    preview_dir: Path,
    sample_key: str,
    rgb_patch: np.ndarray,
    trad_mask: np.ndarray,
    hq_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> None:
    overlay = rgb_patch.copy()
    colors = [
        (trad_mask > 0, (80, 180, 255)),
        (hq_mask > 0, (0, 255, 0)),
        (gt_mask > 0, (255, 0, 255)),
    ]
    for mask, color in colors:
        layer = np.zeros_like(overlay)
        layer[mask] = color
        overlay = cv2.addWeighted(overlay, 1.0, layer, 0.22, 0.0)
    out = np.concatenate(
        [
            rgb_patch,
            cv2.cvtColor((trad_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
            cv2.cvtColor((hq_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
            cv2.cvtColor((gt_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
            overlay,
        ],
        axis=1,
    )
    cv2.imwrite(str(preview_dir / f"{sample_key}_preview.jpg"), out)


def _build_gt_instances(coco: dict) -> tuple[dict[int, dict], dict[str, dict], dict[int, list[dict]]]:
    images_by_id = {int(row["id"]): row for row in coco.get("images", [])}
    images_by_stem = {Path(row["file_name"]).stem: row for row in coco.get("images", [])}
    anns_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        if int(ann.get("category_id", 0)) <= 0:
            continue
        anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)
    return images_by_id, images_by_stem, anns_by_image


def build_dataset(
    annotations_json: Path,
    images_dir: Path,
    output_dir: Path,
    candidate_debug_dir: Path,
    hq_sam_checkpoint: Path,
    hq_sam_model_type: str,
    device: str,
    out_size: int,
    abs_pad: int,
    pad_ratio: float,
    bbox_iou_thr: float,
    mask_iou_thr: float,
    limit: int,
    preview_count: int,
    include_dropped: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    patch_dir = output_dir / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index.jsonl"

    coco = _load_json(annotations_json)
    _images_by_id, images_by_stem, anns_by_image = _build_gt_instances(coco)
    candidate_files = sorted(candidate_debug_dir.glob("*_records.json"))
    if not candidate_files:
        raise RuntimeError(f"no candidate debug files found in {candidate_debug_dir}")

    predictor = None
    count = 0
    preview_done = 0
    skipped_no_image = 0
    skipped_no_gt = 0
    skipped_match = 0
    skipped_mask = 0

    with index_path.open("w", encoding="utf-8") as f_index:
        for candidate_file in candidate_files:
            payload = _load_json(candidate_file)
            image_stem = str(payload.get("image_stem") or candidate_file.stem.replace("_records", ""))
            image_info = images_by_stem.get(image_stem)
            if image_info is None:
                skipped_no_image += 1
                continue
            image_path = images_dir / image_info["file_name"]
            if not image_path.exists():
                skipped_no_image += 1
                continue

            ann_list = anns_by_image.get(int(image_info["id"]), [])
            if not ann_list:
                skipped_no_gt += 1
                continue

            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                skipped_no_image += 1
                continue
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            image_hw = image_rgb.shape[:2]
            im_pil = Image.fromarray(image_rgb)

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
                skipped_no_gt += 1
                continue

            predictor_ready = False

            def _ensure_predictor():
                nonlocal predictor, predictor_ready
                if predictor is None:
                    if not hq_sam_checkpoint.exists():
                        return None
                    predictor = _build_sam(hq_sam_checkpoint, hq_sam_model_type, device)
                if not predictor_ready:
                    predictor.set_image(image_rgb)
                    predictor_ready = True
                return predictor

            for rec in payload.get("records", []):
                if limit > 0 and count >= limit:
                    print(
                        f"build_refinement_dataset: exported={count}, skipped_no_image={skipped_no_image}, "
                        f"skipped_no_gt={skipped_no_gt}, skipped_match={skipped_match}, skipped_mask={skipped_mask}"
                    )
                    return
                if not include_dropped and str(rec.get("final_status", "")) != "kept":
                    continue

                box_raw = rec.get("box", [])
                if len(box_raw) != 4:
                    skipped_match += 1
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
                    skipped_match += 1
                    continue

                trad_contour = _deserialize_contour(rec.get("trad_contour"))
                hq_contour = _deserialize_contour(rec.get("hq_contour"))

                if trad_contour is None:
                    trad_contour = extract_traditional_contour(im_pil, candidate_box)
                if hq_contour is None:
                    predictor_obj = _ensure_predictor()
                    if predictor_obj is not None:
                        hq_contour = _build_hq_contour(predictor_obj, candidate_box, image_hw)

                trad_mask_full = contour_to_full_mask(trad_contour, image_rgb.shape)
                hq_mask_full = contour_to_full_mask(hq_contour, image_rgb.shape)
                gt_mask_full = best_gt["mask_full"]
                if trad_mask_full.sum() == 0 and hq_mask_full.sum() == 0:
                    skipped_mask += 1
                    continue

                trad_gt_iou = _mask_iou(trad_mask_full, gt_mask_full) if trad_mask_full.sum() > 0 else 0.0
                hq_gt_iou = _mask_iou(hq_mask_full, gt_mask_full) if hq_mask_full.sum() > 0 else 0.0
                if max(trad_gt_iou, hq_gt_iou) < float(mask_iou_thr):
                    skipped_mask += 1
                    continue

                roi = _collect_roi_box(
                    image_hw,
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

                input_patch = np.concatenate(
                    [
                        rgb_patch.astype(np.float32).transpose(2, 0, 1) / 255.0,
                        hq_patch[None, ...].astype(np.float32),
                        trad_patch[None, ...].astype(np.float32),
                    ],
                    axis=0,
                )
                gt_mask_patch = gt_patch[None, ...].astype(np.float32)

                final_source = str(rec.get("final_source", "")).strip()
                if not final_source:
                    final_source = "trad" if trad_gt_iou >= hq_gt_iou else "hq"

                box_idx = int(rec.get("box_idx", -1))
                sample_key = f"img{image_stem}_box{box_idx:03d}_ann{best_gt['ann_id']:05d}"
                npz_path = patch_dir / f"{sample_key}.npz"
                np.savez_compressed(
                    npz_path,
                    input_patch=input_patch,
                    rgb_patch=rgb_patch.astype(np.uint8),
                    hq_mask_patch=hq_patch.astype(np.uint8),
                    trad_mask_patch=trad_patch.astype(np.uint8),
                    gt_mask_patch=gt_mask_patch.astype(np.float32),
                )

                record = {
                    "image_stem": image_stem,
                    "ann_id": int(best_gt["ann_id"]),
                    "box_idx": box_idx,
                    "final_source": final_source,
                    "final_status": str(rec.get("final_status", "")),
                    "has_blade_evidence": bool(rec.get("has_blade_evidence", False)),
                    "matched_gt_bbox_iou": float(best_bbox_iou),
                    "trad_gt_iou": float(trad_gt_iou),
                    "hq_gt_iou": float(hq_gt_iou),
                    "roi_xyxy": [int(v) for v in roi],
                    "orig_bbox_xyxy": [float(v) for v in candidate_box.tolist()],
                    "image_path": str(image_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "candidate_debug_path": str(candidate_file.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "npz_path": str(npz_path.relative_to(output_dir)).replace("\\", "/"),
                }
                f_index.write(json.dumps(record, ensure_ascii=False) + "\n")

                if preview_done < preview_count:
                    _save_preview(preview_dir, sample_key, rgb_patch, trad_patch, hq_patch, gt_patch)
                    preview_done += 1
                count += 1

    print(
        f"build_refinement_dataset: exported={count}, skipped_no_image={skipped_no_image}, "
        f"skipped_no_gt={skipped_no_gt}, skipped_match={skipped_match}, skipped_mask={skipped_mask}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ROI refinement dataset from candidate_debug records and GT instance masks."
    )
    parser.add_argument("--annotations-json", type=Path, required=True, help="COCO instances json path, e.g. dataset/data/annotations/instances_train.json")
    parser.add_argument("--images-dir", type=Path, required=True, help="Image directory matching the COCO file")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for npz patches and index.jsonl")
    parser.add_argument("--candidate-debug-dir", type=Path, required=True, help="Directory containing *_records.json exported from candidate_debug")
    parser.add_argument("--hq-sam-checkpoint", type=Path, default=PROJECT_ROOT / "sam_hq_vit_h.pth", help="HQ-SAM checkpoint path, used only when candidate json lacks hq_contour")
    parser.add_argument("--hq-sam-model-type", type=str, default="vit_h", help="HQ-SAM backbone type")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device for HQ-SAM inference")
    parser.add_argument("--out-size", type=int, default=160, help="Output patch size")
    parser.add_argument("--abs-pad", type=int, default=24, help="Absolute ROI padding in pixels")
    parser.add_argument("--pad-ratio", type=float, default=0.10, help="Relative ROI padding ratio")
    parser.add_argument("--bbox-iou-thr", type=float, default=0.30, help="Minimum IoU between candidate box and GT bbox")
    parser.add_argument("--mask-iou-thr", type=float, default=0.00, help="Minimum max(trad_gt_iou, hq_gt_iou) required to keep a sample")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on number of exported samples")
    parser.add_argument("--preview-count", type=int, default=12, help="How many preview images to save")
    parser.add_argument("--include-dropped", action="store_true", help="Also export dropped candidates instead of only final kept candidates")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_dataset(
        annotations_json=args.annotations_json,
        images_dir=args.images_dir,
        output_dir=args.output_dir,
        candidate_debug_dir=args.candidate_debug_dir,
        hq_sam_checkpoint=args.hq_sam_checkpoint,
        hq_sam_model_type=args.hq_sam_model_type,
        device=args.device,
        out_size=args.out_size,
        abs_pad=args.abs_pad,
        pad_ratio=args.pad_ratio,
        bbox_iou_thr=args.bbox_iou_thr,
        mask_iou_thr=args.mask_iou_thr,
        limit=args.limit,
        preview_count=args.preview_count,
        include_dropped=args.include_dropped,
    )


if __name__ == "__main__":
    main()
