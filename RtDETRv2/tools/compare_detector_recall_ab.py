import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from references.deploy.rtdetrv2_hqsam_infer_v2 import _build_rtdetr_model, _list_images, _resolve_path  # noqa: E402
from src.misc.detector_infer import run_detector_boxes  # noqa: E402
from src.misc.detector_infer import run_detector_boxes_merged  # noqa: E402
from src.misc.detector_infer import run_detector_boxes_tiled  # noqa: E402
from tools.decompose_seg_errors import _load_gt_instances  # noqa: E402
from tools.diagnose_detector_recall import _compute_box_matches  # noqa: E402


def _area_bin(area_ratio):
    if area_ratio < 0.005:
        return "tiny"
    if area_ratio < 0.02:
        return "small"
    if area_ratio < 0.08:
        return "medium"
    return "large"


def _summarize_variant(matches, image_area):
    miss_rows = [row for row in matches if row["missed"]]
    miss_by_class = Counter(int(row["class_id"]) for row in miss_rows)
    miss_by_area = Counter(
        _area_bin(float(row["area"]) / float(max(1, image_area)))
        for row in miss_rows
    )
    return {
        "missed_count": int(len(miss_rows)),
        "covered_count": int(len(matches) - len(miss_rows)),
        "miss_by_class": {str(k): int(v) for k, v in sorted(miss_by_class.items())},
        "miss_by_area_bin": dict(sorted(miss_by_area.items())),
    }


def main():
    parser = argparse.ArgumentParser(description="比较 full-image 与 tiled detector recall 的 A/B 结果")
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True)
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--label-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--score-thr", type=float, default=0.45)
    parser.add_argument("--soft-nms-sigma", type=float, default=0.5)
    parser.add_argument("--soft-nms-score-thr", type=float, default=0.16)
    parser.add_argument("--box-cover-thr", type=float, default=0.5)
    parser.add_argument(
        "--variant-mode",
        type=str,
        default="tiled",
        choices=["tiled", "merged"],
    )
    parser.add_argument("--tile-size", type=int, default=1536)
    parser.add_argument("--tile-stride", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    config_path = _resolve_path(args.config, "config")
    resume_path = _resolve_path(args.resume, "resume")
    image_dir = _resolve_path(args.image_dir, "image_dir")
    label_dir = _resolve_path(args.label_dir, "label_dir")
    save_dir = _resolve_path(args.save_dir, "save_dir", allow_missing=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    model = _build_rtdetr_model(config_path, resume_path, args.device)
    image_paths = _list_images(image_dir)
    if args.limit > 0:
        image_paths = image_paths[: int(args.limit)]

    per_image_rows = []
    baseline_missed_total = 0
    variant_missed_total = 0
    baseline_area_counter = Counter()
    variant_area_counter = Counter()

    for image_path in image_paths:
        stem = image_path.stem
        image_pil = Image.open(image_path).convert("RGB")
        image_bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        image_area = int(max(1, image_bgr.shape[0] * image_bgr.shape[1]))
        gt_instances = _load_gt_instances(label_dir / f"{stem}.txt", image_bgr.shape)

        baseline_boxes = run_detector_boxes(
            model=model,
            image_pil=image_pil,
            device=args.device,
            score_thr=args.score_thr,
            soft_nms_sigma=args.soft_nms_sigma,
            soft_nms_score_thr=args.soft_nms_score_thr,
        )
        if args.variant_mode == "merged":
            variant_boxes = run_detector_boxes_merged(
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
            variant_boxes = run_detector_boxes_tiled(
                model=model,
                image_pil=image_pil,
                device=args.device,
                score_thr=args.score_thr,
                soft_nms_sigma=args.soft_nms_sigma,
                soft_nms_score_thr=args.soft_nms_score_thr,
                tile_size=args.tile_size,
                tile_stride=args.tile_stride,
            )

        baseline_matches = _compute_box_matches(gt_instances, baseline_boxes, cover_thr=args.box_cover_thr)
        variant_matches = _compute_box_matches(gt_instances, variant_boxes, cover_thr=args.box_cover_thr)
        baseline_summary = _summarize_variant(baseline_matches, image_area=image_area)
        variant_summary = _summarize_variant(variant_matches, image_area=image_area)

        baseline_missed_total += int(baseline_summary["missed_count"])
        variant_missed_total += int(variant_summary["missed_count"])
        baseline_area_counter.update(baseline_summary["miss_by_area_bin"])
        variant_area_counter.update(variant_summary["miss_by_area_bin"])

        improved_instances = []
        regressed_instances = []
        variant_by_idx = {int(row["instance_idx"]): row for row in variant_matches}
        for base_row in baseline_matches:
            variant_row = variant_by_idx[int(base_row["instance_idx"])]
            if base_row["missed"] and not variant_row["missed"]:
                improved_instances.append(
                    {
                        "instance_idx": int(base_row["instance_idx"]),
                        "class_id": int(base_row["class_id"]),
                        "baseline_cover": float(base_row["max_box_cover"]),
                        "variant_cover": float(variant_row["max_box_cover"]),
                    }
                )
            elif (not base_row["missed"]) and variant_row["missed"]:
                regressed_instances.append(
                    {
                        "instance_idx": int(base_row["instance_idx"]),
                        "class_id": int(base_row["class_id"]),
                        "baseline_cover": float(base_row["max_box_cover"]),
                        "variant_cover": float(variant_row["max_box_cover"]),
                    }
                )

        per_image_rows.append(
            {
                "image_stem": stem,
                "gt_count": int(len(gt_instances)),
                "baseline_box_count": int(baseline_boxes.shape[0]),
                "variant_box_count": int(variant_boxes.shape[0]),
                "baseline_missed": int(baseline_summary["missed_count"]),
                "variant_missed": int(variant_summary["missed_count"]),
                "miss_delta": int(baseline_summary["missed_count"] - variant_summary["missed_count"]),
                "improved_instance_count": int(len(improved_instances)),
                "regressed_instance_count": int(len(regressed_instances)),
                "improved_instances": improved_instances[:10],
                "regressed_instances": regressed_instances[:10],
            }
        )
        print(
            f"[ab] {stem}: baseline_missed={baseline_summary['missed_count']} "
            f"{args.variant_mode}_missed={variant_summary['missed_count']}"
        )

    per_image_rows = sorted(
        per_image_rows,
        key=lambda row: (-int(row["miss_delta"]), -int(row["improved_instance_count"]), row["image_stem"]),
    )
    summary = {
        "image_total": int(len(per_image_rows)),
        "box_cover_thr": float(args.box_cover_thr),
        "variant_mode": str(args.variant_mode),
        "tile_size": int(args.tile_size),
        "tile_stride": int(args.tile_stride),
        "baseline": {
            "name": "full_image",
            "missed_total": int(baseline_missed_total),
            "miss_by_area_bin": dict(sorted(baseline_area_counter.items())),
        },
        "variant": {
            "name": "merged_image" if args.variant_mode == "merged" else "tiled_image",
            "missed_total": int(variant_missed_total),
            "miss_by_area_bin": dict(sorted(variant_area_counter.items())),
        },
        "delta": {
            "missed_reduction": int(baseline_missed_total - variant_missed_total),
        },
        "top_improved_images": per_image_rows[:10],
        "top_regressed_images": sorted(
            per_image_rows,
            key=lambda row: (-int(row["regressed_instance_count"]), int(row["miss_delta"]), row["image_stem"]),
        )[:10],
    }

    (save_dir / "per_image.json").write_text(
        json.dumps(per_image_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (save_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved A/B summary to {save_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
