import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from references.deploy.rtdetrv2_hqsam_infer_v2 import _build_rtdetr_model, _resolve_path  # noqa: E402
from tools.decompose_seg_errors import (  # noqa: E402
    _best_component_iou,
    _boxes_after_threshold_and_softnms,
    _connected_components,
    _load_gt_instances,
)
from tools.diagnose_detector_recall import _compute_box_matches  # noqa: E402


def _load_jsonl_rows(paths):
    rows = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _load_image_map(image_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return {p.stem: p for p in sorted(Path(image_dir).glob("*")) if p.suffix.lower() in exts}


def _load_debug_records(debug_dir, stem):
    path = Path(debug_dir) / f"{stem}_records.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    out = {}
    for rec in payload.get("records", []):
        out[int(rec.get("box_idx", -1))] = rec
    return out


def _parse_debug_log(debug_log_path, target_stems):
    target_stems = set(target_stems)
    per_image_lines = defaultdict(list)
    per_image_idx_events = defaultdict(lambda: defaultdict(list))
    current_stem = None
    image_pat = re.compile(r"run_single:start image=.*[\\/]([^\\/]+?)\.(?:jpg|jpeg|png|bmp|tif|tiff)", re.IGNORECASE)
    idx_pat = re.compile(r"idx=(\d+)")

    for raw_line in Path(debug_log_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        m = image_pat.search(line)
        if m:
            stem = m.group(1)
            current_stem = stem if stem in target_stems else None
            continue
        if current_stem is None:
            continue
        if "prepare:" in line or "post_refine:" in line:
            per_image_lines[current_stem].append(line)
            idx_match = idx_pat.search(line)
            if idx_match:
                per_image_idx_events[current_stem][int(idx_match.group(1))].append(line)
    return per_image_lines, per_image_idx_events


def _find_component_by_idx(components, component_idx):
    for comp in components:
        if int(comp["component_idx"]) == int(component_idx):
            return comp
    return None


def _match_record_by_box_idx(records_by_box, box_idx):
    return records_by_box.get(int(box_idx)) if int(box_idx) >= 0 else None


def _diagnose_root_cause(instance_row, box_match, idx_events, image_events, record):
    ref_iou = float(instance_row.get("ref_best_iou", 0.0))
    final_iou = float(instance_row.get("final_best_iou", 0.0))
    cover = float(box_match.get("max_box_cover", 0.0))
    gap = ref_iou - final_iou

    tags = []
    summary = "selection_or_refine_issue"
    if any("prepare:head_keep_original" in ev for ev in idx_events):
        tags.append("head_keep_original")
        if any("reason=no_hq_fallback" in ev for ev in idx_events):
            summary = "head_kept_original_no_hq_fallback"
        else:
            summary = "head_kept_original"
    elif any("prepare:head_fallback_hq" in ev for ev in idx_events):
        tags.append("head_fallback_hq")
        summary = "hq_fallback_still_bad"
    elif any("prepare:head_reject" in ev for ev in idx_events):
        tags.append("head_reject")
        source = "unknown"
        for ev in idx_events:
            m = re.search(r"source=([a-zA-Z0-9_]+)", ev)
            if m:
                source = m.group(1)
                break
        summary = f"head_reject_source_{source}"
    elif record is not None and str(record.get("final_source", "")):
        source = str(record.get("final_source"))
        tags.append(f"record_source:{source}")
        summary = f"final_source_{source}"

    if gap >= 0.30:
        tags.append("final_much_worse_than_ref")
        if any("post_refine:done" in ev for ev in image_events):
            summary = f"{summary}+post_refine_or_final_selection"
    elif gap >= 0.15:
        tags.append("final_worse_than_ref")

    if cover >= 0.75:
        tags.append("detector_cover_good")
    elif cover >= 0.50:
        tags.append("detector_cover_ok")

    if ref_iou >= 0.50 and final_iou < 0.30:
        tags.append("ref_good_final_bad")
    elif ref_iou >= 0.30 and final_iou < 0.30:
        tags.append("ref_borderline_final_bad")

    return {
        "root_cause": summary,
        "tags": tags,
        "gap_ref_minus_final": gap,
    }


def _draw_instance_panel(image_bgr, stem, crop_box, gt_mask, ref_mask, final_mask, det_box, instance_row, box_match, diagnosis):
    x0, y0, x1, y1 = [int(v) for v in crop_box]
    crop = image_bgr[y0:y1, x0:x1].copy()
    if crop.size == 0:
        return None

    gt_roi = (gt_mask[y0:y1, x0:x1] > 0)
    ref_roi = (ref_mask[y0:y1, x0:x1] > 0)
    final_roi = (final_mask[y0:y1, x0:x1] > 0)

    overlay = crop.copy()
    overlay[gt_roi] = (0.35 * overlay[gt_roi] + 0.65 * np.array([0, 220, 0])).astype(np.uint8)
    overlay[ref_roi] = (0.35 * overlay[ref_roi] + 0.65 * np.array([255, 80, 40])).astype(np.uint8)
    overlay[final_roi] = (0.35 * overlay[final_roi] + 0.65 * np.array([60, 60, 255])).astype(np.uint8)

    for mask, color in ((gt_mask, (0, 220, 0)), (ref_mask, (255, 80, 40)), (final_mask, (60, 60, 255))):
        cnts, _ = cv2.findContours((mask[y0:y1, x0:x1] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in cnts:
            cv2.drawContours(overlay, [contour], -1, color, 2, lineType=cv2.LINE_AA)

    if det_box is not None:
        bx0, by0, bx1, by1 = [int(round(v)) for v in det_box]
        cv2.rectangle(overlay, (bx0 - x0, by0 - y0), (bx1 - x0, by1 - y0), (0, 255, 255), 2, lineType=cv2.LINE_AA)

    footer_lines = [
        f"{stem} inst={int(instance_row['instance_idx'])} class={int(instance_row['class_id'])} root={diagnosis['root_cause']}",
        "green=GT  orange=ref_mask  red=final_mask  yellow=best det box",
        (
            f"cover={float(box_match['max_box_cover']):.3f} "
            f"ref_iou={float(instance_row['ref_best_iou']):.3f} "
            f"final_iou={float(instance_row['final_best_iou']):.3f} "
            f"gap={float(diagnosis['gap_ref_minus_final']):.3f}"
        ),
        f"tags={', '.join(diagnosis['tags']) if diagnosis['tags'] else 'none'}",
    ]

    footer_h = max(150, 26 * (len(footer_lines) + 1))
    footer = np.full((footer_h, overlay.shape[1], 3), 245, dtype=np.uint8)
    yy = 28
    for line in footer_lines:
        cv2.putText(footer, line, (12, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 2, cv2.LINE_AA)
        yy += 24
    return np.concatenate([overlay, footer], axis=0)


def main():
    parser = argparse.ArgumentParser(description="对 final decision issue 做实例级诊断与可视化")
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True)
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--label-dir", type=str, required=True)
    parser.add_argument("--per-instance-jsonl", type=str, nargs="+", required=True)
    parser.add_argument("--final-mask-dir", type=str, required=True)
    parser.add_argument("--ref-mask-dir", type=str, required=True)
    parser.add_argument("--debug-log-path", type=str, required=True)
    parser.add_argument("--debug-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--stems", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--score-thr", type=float, default=0.45)
    parser.add_argument("--soft-nms-sigma", type=float, default=0.5)
    parser.add_argument("--soft-nms-score-thr", type=float, default=0.16)
    parser.add_argument("--box-cover-thr", type=float, default=0.5)
    parser.add_argument("--max-instances-per-image", type=int, default=3)
    parser.add_argument("--crop-pad", type=int, default=80)
    args = parser.parse_args()

    config_path = _resolve_path(args.config, "config")
    resume_path = _resolve_path(args.resume, "resume")
    image_dir = _resolve_path(args.image_dir, "image_dir")
    label_dir = _resolve_path(args.label_dir, "label_dir")
    final_mask_dir = _resolve_path(args.final_mask_dir, "final_mask_dir")
    ref_mask_dir = _resolve_path(args.ref_mask_dir, "ref_mask_dir")
    debug_dir = _resolve_path(args.debug_dir, "debug_dir")
    save_dir = _resolve_path(args.save_dir, "save_dir", allow_missing=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    stems = [s.strip() for s in str(args.stems).split(",") if s.strip()]
    image_map = _load_image_map(image_dir)
    rows = _load_jsonl_rows(args.per_instance_jsonl)
    target_rows = [
        row for row in rows
        if row.get("category") == "final_decision_issue" and row.get("image_stem") in stems
    ]
    per_image_rows = defaultdict(list)
    for row in target_rows:
        per_image_rows[row["image_stem"]].append(row)

    per_image_lines, per_image_idx_events = _parse_debug_log(args.debug_log_path, stems)
    model = _build_rtdetr_model(config_path, resume_path, args.device)

    summary_rows = []
    for stem in stems:
        image_path = image_map[stem]
        image_pil = Image.open(image_path).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        gt_instances = _load_gt_instances(label_dir / f"{stem}.txt", image_bgr.shape)
        gt_by_idx = {int(gt["instance_idx"]): gt for gt in gt_instances}
        boxes = _boxes_after_threshold_and_softnms(
            model=model,
            image_pil=image_pil,
            device=args.device,
            score_thr=args.score_thr,
            soft_nms_sigma=args.soft_nms_sigma,
            soft_nms_score_thr=args.soft_nms_score_thr,
        )
        box_matches = _compute_box_matches(gt_instances, boxes, cover_thr=args.box_cover_thr)
        box_by_inst = {int(rec["instance_idx"]): rec for rec in box_matches}

        final_mask = cv2.imread(str(final_mask_dir / f"{stem}_final_mask.png"), cv2.IMREAD_GRAYSCALE)
        ref_mask = cv2.imread(str(ref_mask_dir / f"{stem}_ref_mask.png"), cv2.IMREAD_GRAYSCALE)
        if final_mask is None or ref_mask is None:
            raise RuntimeError(f"missing cached masks for {stem}")
        final_components = _connected_components(final_mask, min_area=20)
        ref_components = _connected_components(ref_mask, min_area=20)
        records_by_box = _load_debug_records(debug_dir, stem)

        image_rows = sorted(
            per_image_rows.get(stem, []),
            key=lambda row: (float(row.get("final_best_iou", 0.0)) - float(row.get("ref_best_iou", 0.0)), float(row.get("final_best_iou", 0.0))),
        )[: int(args.max_instances_per_image)]

        for rank, row in enumerate(image_rows, start=1):
            inst_idx = int(row["instance_idx"])
            gt = gt_by_idx[inst_idx]
            box_match = box_by_inst.get(inst_idx, {"best_box_idx": -1, "max_box_cover": 0.0})
            best_box_idx = int(box_match["best_box_idx"])
            idx_events = per_image_idx_events.get(stem, {}).get(best_box_idx, [])
            image_events = per_image_lines.get(stem, [])
            record = _match_record_by_box_idx(records_by_box, best_box_idx)
            diagnosis = _diagnose_root_cause(row, box_match, idx_events, image_events, record)

            ref_iou, ref_comp_idx = _best_component_iou(gt["mask"], ref_components, bbox=gt["bbox"])
            final_iou, final_comp_idx = _best_component_iou(gt["mask"], final_components, bbox=gt["bbox"])
            ref_comp = _find_component_by_idx(ref_components, ref_comp_idx)
            final_comp = _find_component_by_idx(final_components, final_comp_idx)

            boxes_for_crop = [gt["bbox"]]
            if best_box_idx >= 0 and best_box_idx < boxes.shape[0]:
                det_box = boxes[best_box_idx]
                boxes_for_crop.append(det_box.tolist())
            else:
                det_box = None
            if ref_comp is not None:
                boxes_for_crop.append(ref_comp["bbox"])
            if final_comp is not None:
                boxes_for_crop.append(final_comp["bbox"])

            x0 = max(0, int(min(b[0] for b in boxes_for_crop)) - int(args.crop_pad))
            y0 = max(0, int(min(b[1] for b in boxes_for_crop)) - int(args.crop_pad))
            x1 = min(image_bgr.shape[1], int(max(b[2] for b in boxes_for_crop)) + int(args.crop_pad))
            y1 = min(image_bgr.shape[0], int(max(b[3] for b in boxes_for_crop)) + int(args.crop_pad))

            panel = _draw_instance_panel(
                image_bgr=image_bgr,
                stem=stem,
                crop_box=(x0, y0, x1, y1),
                gt_mask=gt["mask"],
                ref_mask=ref_mask,
                final_mask=final_mask,
                det_box=det_box,
                instance_row=row,
                box_match=box_match,
                diagnosis=diagnosis,
            )
            if panel is not None:
                out_path = save_dir / f"{stem}_inst{inst_idx:03d}_rank{rank}_{diagnosis['root_cause']}.jpg"
                cv2.imwrite(str(out_path), panel)
            else:
                out_path = None

            summary_rows.append(
                {
                    "image_stem": stem,
                    "instance_idx": inst_idx,
                    "class_id": int(row["class_id"]),
                    "gt_bbox": row["gt_bbox"],
                    "best_box_idx": best_box_idx,
                    "best_box_cover": float(box_match["max_box_cover"]),
                    "ref_best_iou": float(row["ref_best_iou"]),
                    "final_best_iou": float(row["final_best_iou"]),
                    "ref_component_idx": int(ref_comp_idx),
                    "final_component_idx": int(final_comp_idx),
                    "root_cause": diagnosis["root_cause"],
                    "tags": diagnosis["tags"],
                    "matched_record_final_source": str(record.get("final_source")) if record is not None else "",
                    "idx_events": idx_events,
                    "panel_path": str(out_path) if out_path is not None else "",
                }
            )

    report = {
        "stems": stems,
        "instance_count": len(summary_rows),
        "rows": summary_rows,
    }
    (save_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
