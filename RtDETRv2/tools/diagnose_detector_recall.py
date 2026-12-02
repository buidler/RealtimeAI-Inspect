import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from references.deploy.rtdetrv2_hqsam_infer_v2 import _build_rtdetr_model, _resolve_path  # noqa: E402
from src.misc.detector_infer import run_detector_boxes  # noqa: E402
from src.misc.detector_infer import run_detector_boxes_merged  # noqa: E402
from tools.decompose_seg_errors import _box_cover, _load_gt_instances  # noqa: E402


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_jsonl_rows(paths):
    rows = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _merge_per_image(paths):
    rows = []
    for path in paths:
        rows.extend(_load_json(path))
    return rows


def _image_lookup(image_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return {p.stem: p for p in sorted(Path(image_dir).glob("*")) if p.suffix.lower() in exts}


def _area_bin(area_ratio):
    if area_ratio < 0.005:
        return "tiny"
    if area_ratio < 0.02:
        return "small"
    if area_ratio < 0.08:
        return "medium"
    return "large"


def _coverage_bin(max_cover):
    if max_cover < 0.1:
        return "<0.1"
    if max_cover < 0.3:
        return "0.1-0.3"
    if max_cover < 0.5:
        return "0.3-0.5"
    if max_cover < 0.8:
        return "0.5-0.8"
    return ">=0.8"


def _compute_box_matches(gt_instances, boxes, cover_thr):
    results = []
    for gt in gt_instances:
        max_cover = 0.0
        best_box_idx = -1
        for box_idx, box in enumerate(boxes):
            cover = _box_cover(gt["bbox"], box)
            if cover > max_cover:
                max_cover = float(cover)
                best_box_idx = int(box_idx)
        results.append(
            {
                "instance_idx": int(gt["instance_idx"]),
                "class_id": int(gt["class_id"]),
                "bbox": [int(v) for v in gt["bbox"]],
                "area": int(gt["area"]),
                "max_box_cover": float(max_cover),
                "best_box_idx": int(best_box_idx),
                "missed": bool(max_cover < float(cover_thr)),
            }
        )
    return results


def _draw_panel(image_bgr, boxes, gt_matches, stem, footer_lines):
    canvas = image_bgr.copy()
    for box_idx, box in enumerate(boxes):
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (40, 40, 220), 1, lineType=cv2.LINE_AA)
        cv2.putText(canvas, str(box_idx), (x0, max(18, y0 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 220), 1, cv2.LINE_AA)

    for rec in gt_matches:
        x0, y0, x1, y1 = [int(v) for v in rec["bbox"]]
        color = (0, 220, 0) if not rec["missed"] else (0, 215, 255)
        thickness = 2 if rec["missed"] else 1
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thickness, lineType=cv2.LINE_AA)
        label = f"gt{rec['instance_idx']} c{rec['class_id']} cov={rec['max_box_cover']:.2f}"
        cv2.putText(canvas, label, (x0, max(20, y0 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    footer_h = max(140, 28 * (len(footer_lines) + 1))
    footer = np.full((footer_h, canvas.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(footer, f"{stem} detector recall diagnosis", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)
    y = 54
    for line in footer_lines:
        cv2.putText(footer, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (40, 40, 40), 2, cv2.LINE_AA)
        y += 24
    return np.concatenate([canvas, footer], axis=0)


def main():
    parser = argparse.ArgumentParser(description="针对 detector recall 的专项诊断与可视化")
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True)
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--label-dir", type=str, required=True)
    parser.add_argument("--per-image-json", type=str, nargs="+", required=True)
    parser.add_argument("--per-instance-jsonl", type=str, nargs="+", required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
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
    parser.add_argument("--box-cover-thr", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    config_path = _resolve_path(args.config, "config")
    resume_path = _resolve_path(args.resume, "resume")
    image_dir = _resolve_path(args.image_dir, "image_dir")
    label_dir = _resolve_path(args.label_dir, "label_dir")
    save_dir = _resolve_path(args.save_dir, "save_dir", allow_missing=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    image_map = _image_lookup(image_dir)
    per_image = _merge_per_image(args.per_image_json)
    per_instance = _load_jsonl_rows(args.per_instance_jsonl)

    miss_rows = [row for row in per_instance if row.get("category") == "missed_detection"]
    miss_by_class = Counter(int(row["class_id"]) for row in miss_rows)
    miss_by_cover = Counter(_coverage_bin(float(row["max_box_cover"])) for row in miss_rows)
    area_bins = Counter()
    for row in miss_rows:
        stem = row["image_stem"]
        image_path = image_map.get(stem)
        if image_path is None:
            continue
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            continue
        image_area = max(1, image_bgr.shape[0] * image_bgr.shape[1])
        area_bins[_area_bin(float(row["gt_area"]) / float(image_area))] += 1

    top_images = sorted(
        per_image,
        key=lambda row: (-int(row.get("missed_detection", 0)), -int(row.get("gt_count", 0)), row["image_stem"]),
    )[: int(args.top_k)]

    model = _build_rtdetr_model(config_path, resume_path, args.device)
    per_image_report = []
    for rank, row in enumerate(top_images, start=1):
        stem = row["image_stem"]
        image_path = image_map[stem]
        image_pil = Image.open(image_path).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        gt_instances = _load_gt_instances(label_dir / f"{stem}.txt", image_bgr.shape)
        if args.detector_proposal_mode == "merged":
            boxes = run_detector_boxes_merged(
                model=model,
                image_pil=image_pil,
                device=args.device,
                score_thr=args.score_thr,
                soft_nms_sigma=args.soft_nms_sigma,
                soft_nms_score_thr=args.soft_nms_score_thr,
                tile_size=args.tile_size,
                tile_stride=args.tile_stride,
            )
        else:
            boxes = run_detector_boxes(
                model=model,
                image_pil=image_pil,
                device=args.device,
                score_thr=args.score_thr,
                soft_nms_sigma=args.soft_nms_sigma,
                soft_nms_score_thr=args.soft_nms_score_thr,
            )
        gt_matches = _compute_box_matches(gt_instances, boxes, cover_thr=args.box_cover_thr)
        missed_count = sum(1 for rec in gt_matches if rec["missed"])
        covered_count = len(gt_matches) - missed_count
        top_missed = sorted(
            [rec for rec in gt_matches if rec["missed"]],
            key=lambda rec: (rec["max_box_cover"], -rec["area"], rec["instance_idx"]),
        )[:5]

        footer_lines = [
            "red=det boxes, green=covered GT, yellow=missed GT",
            f"gt={len(gt_matches)} det_boxes={int(boxes.shape[0])} covered={covered_count} missed={missed_count}",
            f"missed_ratio={missed_count / max(1, len(gt_matches)):.3f} box_cover_thr={float(args.box_cover_thr):.2f}",
        ]
        for rec in top_missed:
            footer_lines.append(
                f"miss gt{rec['instance_idx']} class={rec['class_id']} cover={rec['max_box_cover']:.3f} best_box={rec['best_box_idx']}"
            )

        panel = _draw_panel(image_bgr, boxes, gt_matches, stem, footer_lines)
        panel_path = save_dir / f"{rank:02d}_{stem}_detector_recall.jpg"
        cv2.imwrite(str(panel_path), panel)

        per_image_report.append(
            {
                "rank": int(rank),
                "image_stem": stem,
                "gt_count": int(len(gt_matches)),
                "det_box_count": int(boxes.shape[0]),
                "missed_count": int(missed_count),
                "covered_count": int(covered_count),
                "panel_path": str(panel_path),
                "top_missed": top_missed,
            }
        )
        print(f"[{rank}/{len(top_images)}] saved {panel_path}")

    summary = {
        "top_k": int(args.top_k),
        "box_cover_thr": float(args.box_cover_thr),
        "detector_proposal_mode": str(args.detector_proposal_mode),
        "tile_size": int(args.tile_size),
        "tile_stride": int(args.tile_stride),
        "missed_total": int(len(miss_rows)),
        "miss_by_class": dict(sorted(miss_by_class.items())),
        "miss_by_cover_bin": dict(miss_by_cover),
        "miss_by_area_bin": dict(area_bins),
        "top_images": per_image_report,
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
