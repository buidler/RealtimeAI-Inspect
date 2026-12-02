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
from tools.decompose_seg_errors import _load_gt_instances, _boxes_after_threshold_and_softnms  # noqa: E402
from tools.diagnose_detector_recall import _compute_box_matches  # noqa: E402
from tools.diagnose_final_decision import _draw_instance_panel  # noqa: E402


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


def _load_debug_records(debug_root, stem):
    root = Path(debug_root)
    exact = list(root.rglob(f"{stem}_records.json"))
    if not exact:
        return {}
    path = exact[0]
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
    image_pat = re.compile(r"run_single:start image=.*[\\/](\d+)\.(?:jpg|jpeg|png|bmp|tif|tiff)", re.IGNORECASE)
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


def _event_contains(events, token):
    return any(token in ev for ev in events)


def _extract_event_source(events):
    for ev in events:
        m = re.search(r"source=([a-zA-Z0-9_]+)", ev)
        if m:
            return m.group(1)
    return ""


def _extract_head_pos(events, which):
    pattern = re.compile(rf"{which}_pos_frac=([0-9.]+)")
    for ev in events:
        m = pattern.search(ev)
        if m:
            return float(m.group(1))
    return None


def _score_candidate(row, cover, root_cause, event_source, record):
    ref_iou = float(row.get("ref_best_iou", 0.0))
    final_iou = float(row.get("final_best_iou", 0.0))
    gap = ref_iou - final_iou

    score = 0.0
    score += 100.0 * gap
    score += 20.0 * max(0.0, ref_iou - 0.80)
    score += 10.0 * max(0.0, cover - 0.80)

    if "head_kept_original" in root_cause:
        score += 12.0
    if "head_reject_source_trad" in root_cause or event_source == "trad":
        score += 8.0
    if record is not None and str(record.get("final_source", "")) == "trad":
        score += 6.0
    if final_iou <= 0.05:
        score += 5.0
    if ref_iou >= 0.90 and cover >= 0.90 and gap >= 0.70:
        score += 8.0
    return float(score)


def _build_root_cause(events, record, row):
    root = "selection_or_refine_issue"
    tags = []

    if _event_contains(events, "prepare:head_keep_original"):
        root = "head_kept_original_no_hq_fallback" if _event_contains(events, "reason=no_hq_fallback") else "head_kept_original"
        tags.append("head_keep_original")
    elif _event_contains(events, "prepare:head_reject"):
        src = _extract_event_source(events) or "unknown"
        root = f"head_reject_source_{src}"
        tags.append("head_reject")
    elif record is not None and str(record.get("final_source", "")):
        root = f"final_source_{str(record.get('final_source', ''))}"
        tags.append(f"record_source:{str(record.get('final_source', ''))}")

    ref_iou = float(row.get("ref_best_iou", 0.0))
    final_iou = float(row.get("final_best_iou", 0.0))
    gap = ref_iou - final_iou
    if gap >= 0.30:
        tags.append("final_much_worse_than_ref")
    elif gap >= 0.15:
        tags.append("final_worse_than_ref")
    if ref_iou >= 0.50 and final_iou < 0.30:
        tags.append("ref_good_final_bad")

    return root, tags


def _recommend_action(root_cause, record, events, row, cover):
    ref_iou = float(row.get("ref_best_iou", 0.0))
    final_iou = float(row.get("final_best_iou", 0.0))
    gap = ref_iou - final_iou
    record_source = str(record.get("final_source", "")) if record is not None else ""

    if "head_kept_original" in root_cause and (_extract_event_source(events) == "trad" or record_source == "trad"):
        return "relax_head_gate_for_trad"
    if "head_reject_source_trad" in root_cause:
        return "allow_hq_after_head_reject"
    if record_source == "trad" and gap >= 0.50:
        return "switch_trad_to_hq_probe"
    if cover >= 0.90 and ref_iou >= 0.90 and final_iou < 0.10:
        return "inspect_post_refine_or_missing_final"
    return "inspect_selection_path"


def _make_crop_box(gt_bbox, det_box, image_shape, pad):
    boxes = [gt_bbox]
    if det_box is not None:
        boxes.append(det_box)
    x0 = max(0, int(min(b[0] for b in boxes)) - int(pad))
    y0 = max(0, int(min(b[1] for b in boxes)) - int(pad))
    x1 = min(int(image_shape[1]), int(max(b[2] for b in boxes)) + int(pad))
    y1 = min(int(image_shape[0]), int(max(b[3] for b in boxes)) + int(pad))
    return x0, y0, x1, y1


def main():
    parser = argparse.ArgumentParser(description="挖掘高价值 final-decision 坏例候选")
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True)
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--label-dir", type=str, required=True)
    parser.add_argument("--per-instance-jsonl", type=str, nargs="+", required=True)
    parser.add_argument("--final-mask-dir", type=str, required=True)
    parser.add_argument("--ref-mask-dir", type=str, required=True)
    parser.add_argument("--debug-log-path", type=str, required=True)
    parser.add_argument("--debug-root", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--stems", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--score-thr", type=float, default=0.45)
    parser.add_argument("--soft-nms-sigma", type=float, default=0.5)
    parser.add_argument("--soft-nms-score-thr", type=float, default=0.16)
    parser.add_argument("--box-cover-thr", type=float, default=0.90)
    parser.add_argument("--ref-iou-thr", type=float, default=0.90)
    parser.add_argument("--gap-thr", type=float, default=0.50)
    parser.add_argument("--topk", type=int, default=12)
    parser.add_argument("--max-panels", type=int, default=8)
    parser.add_argument("--crop-pad", type=int, default=80)
    args = parser.parse_args()

    config_path = _resolve_path(args.config, "config")
    resume_path = _resolve_path(args.resume, "resume")
    image_dir = _resolve_path(args.image_dir, "image_dir")
    label_dir = _resolve_path(args.label_dir, "label_dir")
    final_mask_dir = _resolve_path(args.final_mask_dir, "final_mask_dir")
    ref_mask_dir = _resolve_path(args.ref_mask_dir, "ref_mask_dir")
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

    shortlist = []
    all_candidates = []

    for stem in stems:
        image_path = image_map.get(stem)
        if image_path is None:
            continue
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
        box_matches = _compute_box_matches(gt_instances, boxes, cover_thr=float(args.box_cover_thr))
        box_by_inst = {int(rec["instance_idx"]): rec for rec in box_matches}
        records_by_box = _load_debug_records(args.debug_root, stem)

        final_mask = cv2.imread(str(final_mask_dir / f"{stem}_final_mask.png"), cv2.IMREAD_GRAYSCALE)
        ref_mask = cv2.imread(str(ref_mask_dir / f"{stem}_ref_mask.png"), cv2.IMREAD_GRAYSCALE)
        if final_mask is None or ref_mask is None:
            raise RuntimeError(f"missing cached masks for {stem}")

        for row in per_image_rows.get(stem, []):
            inst_idx = int(row["instance_idx"])
            gt = gt_by_idx.get(inst_idx)
            if gt is None:
                continue

            box_match = box_by_inst.get(inst_idx, {"best_box_idx": -1, "max_box_cover": 0.0})
            best_box_idx = int(box_match.get("best_box_idx", -1))
            cover = float(box_match.get("max_box_cover", 0.0))
            idx_events = per_image_idx_events.get(stem, {}).get(best_box_idx, [])
            record = records_by_box.get(best_box_idx)

            root_cause, tags = _build_root_cause(idx_events, record, row)
            event_source = _extract_event_source(idx_events)
            record_source = str(record.get("final_source", "")) if record is not None else ""
            ref_iou = float(row.get("ref_best_iou", 0.0))
            final_iou = float(row.get("final_best_iou", 0.0))
            gap = ref_iou - final_iou
            trad_head = float(record.get("trad_head_pos_frac", -1.0)) if record is not None else -1.0
            hq_head = float(record.get("hq_head_pos_frac", -1.0)) if record is not None else -1.0
            has_blade = bool(record.get("has_blade_evidence")) if record is not None else False

            candidate = {
                "image_stem": stem,
                "instance_idx": inst_idx,
                "class_id": int(row["class_id"]),
                "gt_bbox": row["gt_bbox"],
                "best_box_idx": best_box_idx,
                "best_box_cover": cover,
                "ref_best_iou": ref_iou,
                "final_best_iou": final_iou,
                "gap_ref_minus_final": gap,
                "root_cause": root_cause,
                "tags": tags,
                "event_source": event_source,
                "record_final_source": record_source,
                "trad_head_pos_frac": trad_head,
                "hq_head_pos_frac": hq_head,
                "has_blade_evidence": has_blade,
                "decision_note": str(record.get("decision_note", "")) if record is not None else "",
                "recommend_action": _recommend_action(root_cause, record, idx_events, row, cover),
                "idx_events": idx_events,
            }
            candidate["value_score"] = _score_candidate(row, cover, root_cause, event_source, record)
            all_candidates.append(candidate)

            source_like_trad = (
                event_source == "trad"
                or record_source == "trad"
                or "head_kept_original" in root_cause
                or "head_reject_source_trad" in root_cause
            )
            high_value = (
                cover >= float(args.box_cover_thr)
                and ref_iou >= float(args.ref_iou_thr)
                and gap >= float(args.gap_thr)
                and source_like_trad
            )
            if high_value:
                shortlist.append(candidate)

    all_candidates.sort(key=lambda x: (-float(x["value_score"]), x["image_stem"], int(x["instance_idx"])))
    shortlist.sort(key=lambda x: (-float(x["value_score"]), x["image_stem"], int(x["instance_idx"])))
    shortlist = shortlist[: int(args.topk)]

    panels_dir = save_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    panel_rows = []
    for rank, cand in enumerate(shortlist[: int(args.max_panels)], start=1):
        stem = cand["image_stem"]
        image_path = image_map[stem]
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        final_mask = cv2.imread(str(final_mask_dir / f"{stem}_final_mask.png"), cv2.IMREAD_GRAYSCALE)
        ref_mask = cv2.imread(str(ref_mask_dir / f"{stem}_ref_mask.png"), cv2.IMREAD_GRAYSCALE)
        gt_instances = _load_gt_instances(label_dir / f"{stem}.txt", image_bgr.shape)
        gt = next((g for g in gt_instances if int(g["instance_idx"]) == int(cand["instance_idx"])), None)
        det_box = None
        if int(cand["best_box_idx"]) >= 0:
            image_pil = Image.open(image_path).convert("RGB")
            boxes = _boxes_after_threshold_and_softnms(
                model=model,
                image_pil=image_pil,
                device=args.device,
                score_thr=args.score_thr,
                soft_nms_sigma=args.soft_nms_sigma,
                soft_nms_score_thr=args.soft_nms_score_thr,
            )
            if int(cand["best_box_idx"]) < boxes.shape[0]:
                det_box = boxes[int(cand["best_box_idx"])].tolist()

        crop_box = _make_crop_box(cand["gt_bbox"], det_box, image_bgr.shape, args.crop_pad)
        diag = {
            "root_cause": cand["root_cause"],
            "tags": cand["tags"],
            "gap_ref_minus_final": cand["gap_ref_minus_final"],
        }
        panel = _draw_instance_panel(
            image_bgr=image_bgr,
            stem=stem,
            crop_box=crop_box,
            gt_mask=gt["mask"],
            ref_mask=ref_mask,
            final_mask=final_mask,
            det_box=det_box,
            instance_row={
                "instance_idx": cand["instance_idx"],
                "class_id": cand["class_id"],
                "ref_best_iou": cand["ref_best_iou"],
                "final_best_iou": cand["final_best_iou"],
            },
            box_match={"max_box_cover": cand["best_box_cover"]},
            diagnosis=diag,
        )
        if panel is not None:
            out_path = panels_dir / f"{rank:02d}_{stem}_inst{int(cand['instance_idx']):03d}_{cand['recommend_action']}.jpg"
            cv2.imwrite(str(out_path), panel)
            cand["panel_path"] = str(out_path)
            panel_rows.append({"rank": rank, "panel_path": str(out_path), "image_stem": stem, "instance_idx": int(cand["instance_idx"])})

    report = {
        "baseline": "v4_1_det045",
        "kept_variant": "v4_3_relaxed_head_gate",
        "stems": stems,
        "thresholds": {
            "box_cover_thr": float(args.box_cover_thr),
            "ref_iou_thr": float(args.ref_iou_thr),
            "gap_thr": float(args.gap_thr),
        },
        "target_instance_total": len(all_candidates),
        "shortlist_count": len(shortlist),
        "shortlist": shortlist,
        "top_candidates_overall": all_candidates[: int(args.topk)],
        "panels": panel_rows,
    }
    (save_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
