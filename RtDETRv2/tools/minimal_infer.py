import argparse
import csv
import json
import runpy
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import cv2
except Exception:
    cv2 = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
V3_SCRIPT = PROJECT_ROOT / "references" / "deploy" / "rtdetrv2_hqsam_infer_v3.py"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _resolve_path(raw_path: str, field_name: str, allow_missing: bool = False) -> Path:
    path = Path(raw_path).expanduser()
    candidates = [path]
    if not path.is_absolute():
        candidates.append(PROJECT_ROOT / path)
        candidates.append(Path.cwd() / path)

    seen = set()
    ordered = []
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            ordered.append(candidate)

    for candidate in ordered:
        if candidate.exists():
            return candidate.resolve()

    if allow_missing:
        return ordered[0].resolve()

    tried = ", ".join(str(candidate.resolve()) for candidate in ordered)
    raise FileNotFoundError(f"{field_name} not found: {raw_path}. tried: {tried}")


def _append_arg(argv, name, value):
    if value is None:
        return
    argv.extend([name, str(value)])


def _append_flag(argv, name, enabled):
    if enabled:
        argv.append(name)


def _list_input_images(args) -> list[Path]:
    if args.im_file:
        return [args.im_file]

    image_dir = args.image_dir
    return sorted(
        p.resolve()
        for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _safe_count_mask_pixels(mask_path: Path):
    if cv2 is None or not mask_path.exists():
        return ""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return ""
    return int(cv2.countNonZero(mask))


def _build_manifest_records(input_images: list[Path], save_dir: Path) -> list[dict]:
    records = []
    for image_path in input_images:
        stem = image_path.stem
        contours_path = save_dir / f"{stem}_hqsam_contours.jpg"
        mask_path = save_dir / f"{stem}_final_mask.png"
        record = {
            "image_name": image_path.name,
            "image_path": str(image_path),
            "contours_output": str(contours_path) if contours_path.exists() else "",
            "mask_output": str(mask_path) if mask_path.exists() else "",
            "success": contours_path.exists() and mask_path.exists(),
            "mask_foreground_pixels": _safe_count_mask_pixels(mask_path),
        }
        records.append(record)
    return records


def _write_manifest_csv(records: list[dict], csv_path: Path) -> None:
    fieldnames = [
        "image_name",
        "image_path",
        "contours_output",
        "mask_output",
        "success",
        "mask_foreground_pixels",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _build_runtime_summary(args, save_dir: Path) -> dict:
    summary = {
        "config": str(args.config),
        "resume": str(args.resume),
        "device": args.device,
        "save_dir": str(save_dir),
        "use_hq_sam": args.use_hq_sam,
        "hq_sam_checkpoint": str(args.hq_sam_checkpoint) if args.hq_sam_checkpoint else "",
        "hq_sam_model_type": args.hq_sam_model_type,
        "boundary_head_ckpt": str(args.boundary_head_ckpt) if args.boundary_head_ckpt else "",
        "task_b_refiner_enabled": bool(args.refiner_ckpt),
        "refiner_ckpt": str(args.refiner_ckpt) if args.refiner_ckpt else "",
        "refiner_input_size": int(args.refiner_input_size),
        "refiner_prob_thr": float(args.refiner_prob_thr),
        "refiner_abs_pad": int(args.refiner_abs_pad),
        "refiner_pad_ratio": float(args.refiner_pad_ratio),
        "score_thr": args.score_thr,
        "skip_existing": args.skip_existing,
        "remove_blade_marks": args.remove_blade_marks,
        "debug_trace": args.debug_trace,
    }
    if args.image_dir:
        summary["image_dir"] = str(args.image_dir)
    if args.im_file:
        summary["im_file"] = str(args.im_file)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Minimal wrapper for RT-DETRv2 + HQ-SAM inference."
    )
    parser.add_argument("--config", required=True, help="RT-DETRv2 config file.")
    parser.add_argument("--resume", required=True, help="RT-DETRv2 checkpoint file.")
    parser.add_argument("--image-dir", default="", help="Input image directory.")
    parser.add_argument("--im-file", default="", help="Single input image.")
    parser.add_argument("--save-dir", required=True, help="Output directory.")
    parser.add_argument(
        "--device",
        default="cuda",
        help="Inference device, e.g. cuda, cuda:0, cpu.",
    )
    parser.add_argument(
        "--score-thr",
        type=float,
        default=0.45,
        help="Detector score threshold.",
    )
    parser.add_argument(
        "--use-hq-sam",
        action="store_true",
        help="Enable HQ-SAM contour refinement.",
    )
    parser.add_argument(
        "--hq-sam-checkpoint",
        default="",
        help="HQ-SAM checkpoint path when HQ-SAM is enabled.",
    )
    parser.add_argument(
        "--hq-sam-model-type",
        default="vit_l",
        help="HQ-SAM model type.",
    )
    parser.add_argument(
        "--boundary-head-ckpt",
        default="",
        help="Boundary head checkpoint path.",
    )
    parser.add_argument(
        "--refiner-ckpt",
        default="",
        help="Task B refiner checkpoint path.",
    )
    parser.add_argument(
        "--refiner-input-size",
        type=int,
        default=160,
        help="Refiner ROI input size.",
    )
    parser.add_argument(
        "--refiner-prob-thr",
        type=float,
        default=0.5,
        help="Refiner mask probability threshold.",
    )
    parser.add_argument(
        "--refiner-abs-pad",
        type=int,
        default=24,
        help="Refiner ROI absolute padding.",
    )
    parser.add_argument(
        "--refiner-pad-ratio",
        type=float,
        default=0.10,
        help="Refiner ROI relative padding ratio.",
    )
    parser.add_argument(
        "--remove-blade-marks",
        action="store_true",
        help="Enable blade-mark removal branch.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip images with existing output files.",
    )
    parser.add_argument(
        "--debug-trace",
        action="store_true",
        help="Enable detailed trace log.",
    )
    args = parser.parse_args()

    if not args.image_dir and not args.im_file:
        raise ValueError("One of --image-dir or --im-file is required.")

    if args.image_dir and args.im_file:
        raise ValueError("Use either --image-dir or --im-file, not both.")

    args.config = _resolve_path(args.config, "config")
    args.resume = _resolve_path(args.resume, "resume")
    save_dir = _resolve_path(args.save_dir, "save_dir", allow_missing=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.image_dir:
        args.image_dir = _resolve_path(args.image_dir, "image_dir")
    if args.im_file:
        args.im_file = _resolve_path(args.im_file, "im_file")

    input_images = _list_input_images(args)
    if not input_images:
        raise ValueError("No supported input images were found.")

    if args.use_hq_sam:
        if not args.hq_sam_checkpoint:
            raise ValueError("--hq-sam-checkpoint is required when --use-hq-sam is enabled.")
        args.hq_sam_checkpoint = _resolve_path(args.hq_sam_checkpoint, "hq_sam_checkpoint")
    else:
        args.hq_sam_checkpoint = ""

    if args.boundary_head_ckpt:
        args.boundary_head_ckpt = _resolve_path(args.boundary_head_ckpt, "boundary_head_ckpt")
    if args.refiner_ckpt:
        args.refiner_ckpt = _resolve_path(args.refiner_ckpt, "refiner_ckpt")

    runtime_summary = _build_runtime_summary(args, save_dir)
    runtime_summary["num_input_images"] = len(input_images)
    runtime_summary["summary_json"] = str(save_dir / "inference_summary.json")
    runtime_summary["manifest_csv"] = str(save_dir / "inference_manifest.csv")
    summary_path = save_dir / "runtime_config.json"
    summary_path.write_text(json.dumps(runtime_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    argv = [str(V3_SCRIPT)]
    _append_arg(argv, "--config", args.config)
    _append_arg(argv, "--resume", args.resume)
    _append_arg(argv, "--save-dir", save_dir)
    _append_arg(argv, "--device", args.device)
    _append_arg(argv, "--score-thr", args.score_thr)
    _append_arg(argv, "--image-dir", args.image_dir if args.image_dir else None)
    _append_arg(argv, "--im-file", args.im_file if args.im_file else None)
    _append_flag(argv, "--use-hq-sam", args.use_hq_sam)
    _append_arg(argv, "--hq-sam-checkpoint", args.hq_sam_checkpoint or None)
    _append_arg(argv, "--hq-sam-model-type", args.hq_sam_model_type if args.use_hq_sam else None)
    _append_arg(argv, "--boundary-head-ckpt", args.boundary_head_ckpt or None)
    _append_arg(argv, "--refiner-ckpt", args.refiner_ckpt or None)
    _append_arg(argv, "--refiner-input-size", args.refiner_input_size if args.refiner_ckpt else None)
    _append_arg(argv, "--refiner-prob-thr", args.refiner_prob_thr if args.refiner_ckpt else None)
    _append_arg(argv, "--refiner-abs-pad", args.refiner_abs_pad if args.refiner_ckpt else None)
    _append_arg(argv, "--refiner-pad-ratio", args.refiner_pad_ratio if args.refiner_ckpt else None)
    _append_flag(argv, "--remove-blade-marks", args.remove_blade_marks)
    _append_flag(argv, "--skip-existing", args.skip_existing)
    _append_flag(argv, "--debug-trace", args.debug_trace)

    sys.argv = argv
    start_time = time.perf_counter()
    try:
        runpy.run_path(str(V3_SCRIPT), run_name="__main__")
    except ModuleNotFoundError as exc:
        if exc.name == "segment_anything_hq":
            raise ModuleNotFoundError(
                "Missing dependency 'segment_anything_hq'. Install HQ-SAM dependencies before running inference."
            ) from exc
        raise
    total_runtime_s = round(time.perf_counter() - start_time, 3)

    manifest_records = _build_manifest_records(input_images, save_dir)
    success_count = sum(1 for item in manifest_records if item["success"])
    failed_count = len(manifest_records) - success_count
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "num_input_images": len(input_images),
        "success_count": success_count,
        "failed_count": failed_count,
        "success_rate": round(success_count / len(manifest_records), 4),
        "total_runtime_s": total_runtime_s,
        "avg_runtime_per_image_s": round(total_runtime_s / len(manifest_records), 3),
        "device": args.device,
        "use_hq_sam": args.use_hq_sam,
        "task_b_refiner_enabled": bool(args.refiner_ckpt),
        "refiner_ckpt": str(args.refiner_ckpt) if args.refiner_ckpt else "",
        "save_dir": str(save_dir),
        "manifest_csv": str(save_dir / "inference_manifest.csv"),
    }
    (save_dir / "inference_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_manifest_csv(manifest_records, save_dir / "inference_manifest.csv")


if __name__ == "__main__":
    main()
