import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from references.deploy.rtdetrv2_hqsam_infer_v2 import _build_rtdetr_model, _resolve_path  # noqa: E402
from tools.decompose_seg_errors import _boxes_after_threshold_and_softnms, _load_gt_instances  # noqa: E402
from tools.diagnose_detector_recall import _compute_box_matches  # noqa: E402


def _parse_float_list(raw):
    values = []
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        values.append(float(part))
    return values


def _image_lookup(image_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return {p.stem: p for p in sorted(Path(image_dir).glob("*")) if p.suffix.lower() in exts}


def main():
    parser = argparse.ArgumentParser(description="在小样本上扫 detector 参数，比较 recall 改善")
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True)
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--label-dir", type=str, required=True)
    parser.add_argument("--save-path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--stems", type=str, required=True, help="comma separated image stems")
    parser.add_argument("--score-thrs", type=str, default="0.6,0.55,0.5,0.45")
    parser.add_argument("--soft-nms-sigmas", type=str, default="0.5,0.7,0.9")
    parser.add_argument("--soft-nms-score-thrs", type=str, default="0.16,0.12,0.08")
    parser.add_argument("--box-cover-thr", type=float, default=0.5)
    args = parser.parse_args()

    config_path = _resolve_path(args.config, "config")
    resume_path = _resolve_path(args.resume, "resume")
    image_dir = _resolve_path(args.image_dir, "image_dir")
    label_dir = _resolve_path(args.label_dir, "label_dir")
    save_path = _resolve_path(args.save_path, "save_path", allow_missing=True)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    stems = [stem.strip() for stem in str(args.stems).split(",") if stem.strip()]
    if not stems:
        raise RuntimeError("stems is empty")
    image_map = _image_lookup(image_dir)

    score_thrs = _parse_float_list(args.score_thrs)
    sigmas = _parse_float_list(args.soft_nms_sigmas)
    soft_score_thrs = _parse_float_list(args.soft_nms_score_thrs)

    model = _build_rtdetr_model(config_path, resume_path, args.device)
    gt_cache = {}
    image_pil_cache = {}
    for stem in stems:
        image_path = image_map.get(stem)
        if image_path is None:
            raise FileNotFoundError(f"missing image for stem={stem}")
        image_pil = Image.open(image_path).convert("RGB")
        image_pil_cache[stem] = image_pil
        gt_cache[stem] = _load_gt_instances(label_dir / f"{stem}.txt", np.array(image_pil).shape)

    rows = []
    for score_thr, sigma, soft_thr in itertools.product(score_thrs, sigmas, soft_score_thrs):
        config_name = f"score{score_thr:.2f}_sigma{sigma:.2f}_soft{soft_thr:.2f}"
        total_gt = 0
        total_missed = 0
        total_boxes = 0
        total_cover = 0.0
        per_image = []

        for stem in stems:
            image_pil = image_pil_cache[stem]
            gt_instances = gt_cache[stem]
            boxes = _boxes_after_threshold_and_softnms(
                model=model,
                image_pil=image_pil,
                device=args.device,
                score_thr=score_thr,
                soft_nms_sigma=sigma,
                soft_nms_score_thr=soft_thr,
            )
            gt_matches = _compute_box_matches(gt_instances, boxes, cover_thr=args.box_cover_thr)
            missed_count = sum(1 for rec in gt_matches if rec["missed"])
            mean_cover = float(np.mean([rec["max_box_cover"] for rec in gt_matches])) if gt_matches else 0.0

            total_gt += len(gt_matches)
            total_missed += missed_count
            total_boxes += int(boxes.shape[0])
            total_cover += sum(float(rec["max_box_cover"]) for rec in gt_matches)
            per_image.append(
                {
                    "image_stem": stem,
                    "gt_count": int(len(gt_matches)),
                    "det_box_count": int(boxes.shape[0]),
                    "missed_count": int(missed_count),
                    "mean_cover": mean_cover,
                }
            )

        avg_cover = total_cover / float(max(1, total_gt))
        avg_boxes = total_boxes / float(max(1, len(stems)))
        miss_rate = total_missed / float(max(1, total_gt))
        score = total_missed * 1000.0 + avg_boxes * 2.0 - avg_cover * 100.0
        rows.append(
            {
                "config_name": config_name,
                "score_thr": float(score_thr),
                "soft_nms_sigma": float(sigma),
                "soft_nms_score_thr": float(soft_thr),
                "total_gt": int(total_gt),
                "total_missed": int(total_missed),
                "miss_rate": miss_rate,
                "avg_boxes_per_image": avg_boxes,
                "avg_cover": avg_cover,
                "ranking_score": score,
                "per_image": per_image,
            }
        )
        print(
            f"{config_name}: missed={total_missed}/{total_gt} "
            f"miss_rate={miss_rate:.3f} avg_boxes={avg_boxes:.1f} avg_cover={avg_cover:.3f}"
        )

    rows.sort(key=lambda row: (row["total_missed"], row["avg_boxes_per_image"], -row["avg_cover"], row["config_name"]))
    report = {
        "stems": stems,
        "box_cover_thr": float(args.box_cover_thr),
        "rows": rows,
        "best": rows[0] if rows else None,
        "baseline": next((row for row in rows if row["score_thr"] == 0.6 and row["soft_nms_sigma"] == 0.5 and row["soft_nms_score_thr"] == 0.16), None),
    }
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved report to {save_path}")
    if report["best"] is not None:
        print(json.dumps(report["best"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
