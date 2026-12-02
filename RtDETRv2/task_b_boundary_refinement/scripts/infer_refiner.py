from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from task_b_boundary_refinement.scripts.refiner_model import build_refiner_model, resolve_refiner_variant  # noqa: E402


def _load_model(ckpt_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)
    model_variant = resolve_refiner_variant(ckpt.get("model_variant", "v1"))
    base_channels = int(ckpt.get("base_channels", 32))
    model = build_refiner_model(model_variant=model_variant, in_channels=5, base_channels=base_channels).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def _make_overlay(rgb: np.ndarray, trad_mask: np.ndarray, hq_mask: np.ndarray, pred_mask: np.ndarray, gt_mask: np.ndarray | None) -> np.ndarray:
    overlay = rgb.copy()
    entries = [
        (trad_mask > 0, (80, 180, 255)),
        (hq_mask > 0, (0, 255, 0)),
        (pred_mask > 0, (255, 0, 0)),
    ]
    if gt_mask is not None:
        entries.append((gt_mask > 0, (255, 0, 255)))
    for mask, color in entries:
        layer = np.zeros_like(overlay)
        layer[mask] = color
        overlay = cv2.addWeighted(overlay, 1.0, layer, 0.22, 0.0)
    return overlay


def run_inference(index_jsonl: Path, ckpt_path: Path, out_dir: Path, device: str, limit: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device_obj = torch.device(device)
    model = _load_model(ckpt_path, device)

    count = 0
    with index_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            npz_path = (index_jsonl.parent / rec["npz_path"]).resolve()
            if not npz_path.exists():
                continue
            data = np.load(npz_path)
            x = torch.from_numpy(data["input_patch"].astype(np.float32))[None, ...].to(device_obj)
            rgb = data["rgb_patch"].astype(np.uint8)
            trad_mask = data["trad_mask_patch"].astype(np.uint8)
            hq_mask = data["hq_mask_patch"].astype(np.uint8)
            gt_mask = data["gt_mask_patch"][0].astype(np.uint8) if "gt_mask_patch" in data else None

            with torch.no_grad():
                logits = model(x)
                pred = (torch.sigmoid(logits)[0, 0].detach().cpu().numpy() >= 0.5).astype(np.uint8)

            overlay = _make_overlay(rgb, trad_mask, hq_mask, pred, gt_mask)
            stem = f"{rec['image_stem']}_ann{int(rec['ann_id']):05d}"
            canvas = np.concatenate(
                [
                    rgb,
                    cv2.cvtColor((trad_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                    cv2.cvtColor((hq_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                    cv2.cvtColor((pred * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                    overlay,
                ],
                axis=1,
            )
            if gt_mask is not None:
                gt_panel = cv2.cvtColor((gt_mask * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                canvas = np.concatenate([canvas, gt_panel], axis=1)
            cv2.imwrite(str(out_dir / f"{stem}_infer.jpg"), canvas)

            count += 1
            if limit > 0 and count >= limit:
                break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ROI boundary refinement inference and save visualization panels.")
    parser.add_argument("--index-jsonl", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--limit", type=int, default=24)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_inference(args.index_jsonl, args.ckpt, args.out_dir, args.device, args.limit)


if __name__ == "__main__":
    main()
