from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from src.misc.contour_post_refine import contour_bounds, contour_to_full_mask, largest_contour_from_mask

_REFINER_CACHE: dict[tuple[str, str], tuple[torch.nn.Module, int]] = {}


def load_refiner_model(ckpt_path: str | Path, device: str = "cuda"):
    ckpt_path = str(Path(ckpt_path).resolve())
    cache_key = (ckpt_path, str(device))
    cached = _REFINER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    from task_b_boundary_refinement.scripts.refiner_model import build_refiner_model, resolve_refiner_variant

    ckpt = torch.load(ckpt_path, map_location=device)
    model_variant = resolve_refiner_variant(ckpt.get("model_variant", "v1"))
    base_channels = int(ckpt.get("base_channels", 32))
    model = build_refiner_model(model_variant=model_variant, in_channels=5, base_channels=base_channels).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    _REFINER_CACHE[cache_key] = (model, base_channels)
    return model, base_channels


def _mask_bbox(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(mask > 0)
    if xs.size == 0 or ys.size == 0:
        return None
    return np.asarray([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def _merge_roi_boxes(image_shape, boxes: list[np.ndarray | None], abs_pad: int, pad_ratio: float) -> tuple[int, int, int, int]:
    h, w = image_shape[:2]
    valid = [np.asarray(b, dtype=np.float32) for b in boxes if b is not None and len(b) == 4]
    if not valid:
        return 0, 0, w, h
    arr = np.vstack(valid)
    x0 = float(np.min(arr[:, 0]))
    y0 = float(np.min(arr[:, 1]))
    x1 = float(np.max(arr[:, 2]))
    y1 = float(np.max(arr[:, 3]))
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    pad = max(int(abs_pad), int(round(max(bw, bh) * float(pad_ratio))))
    x0 = max(0, int(np.floor(x0)) - pad)
    y0 = max(0, int(np.floor(y0)) - pad)
    x1 = min(w, int(np.ceil(x1)) + pad)
    y1 = min(h, int(np.ceil(y1)) + pad)
    return x0, y0, x1, y1


def _resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)


def refine_contour_with_model(
    image_np_orig: np.ndarray,
    base_box,
    final_contour,
    hq_mask_full: np.ndarray | None,
    trad_mask_full: np.ndarray | None,
    refiner_model,
    refiner_device: str = "cuda",
    refiner_input_size: int = 160,
    refiner_prob_thr: float = 0.5,
    refiner_abs_pad: int = 24,
    refiner_pad_ratio: float = 0.10,
):
    if final_contour is None or len(final_contour) < 3 or refiner_model is None:
        return final_contour, None

    base_box = np.asarray(base_box, dtype=np.float32)
    current_mask_full = contour_to_full_mask(final_contour, image_np_orig.shape)
    roi = _merge_roi_boxes(
        image_np_orig.shape,
        [
            base_box,
            np.asarray(contour_bounds(final_contour), dtype=np.float32) if contour_bounds(final_contour) is not None else None,
            _mask_bbox(current_mask_full),
            _mask_bbox(hq_mask_full) if hq_mask_full is not None else None,
            _mask_bbox(trad_mask_full) if trad_mask_full is not None else None,
        ],
        abs_pad=refiner_abs_pad,
        pad_ratio=refiner_pad_ratio,
    )
    x0, y0, x1, y1 = roi
    if x1 <= x0 or y1 <= y0:
        return final_contour, None

    rgb_patch = image_np_orig[y0:y1, x0:x1]
    if rgb_patch.size == 0:
        return final_contour, None
    hq_patch = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8) if hq_mask_full is None else hq_mask_full[y0:y1, x0:x1].astype(np.uint8)
    trad_patch = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8) if trad_mask_full is None else trad_mask_full[y0:y1, x0:x1].astype(np.uint8)

    rgb_in = cv2.resize(rgb_patch, (refiner_input_size, refiner_input_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    hq_in = _resize_mask(hq_patch, refiner_input_size).astype(np.float32)
    trad_in = _resize_mask(trad_patch, refiner_input_size).astype(np.float32)
    x = np.concatenate(
        [
            rgb_in.transpose(2, 0, 1) / 255.0,
            hq_in[None, ...],
            trad_in[None, ...],
        ],
        axis=0,
    )
    x_t = torch.from_numpy(x[None, ...]).to(refiner_device)

    with torch.no_grad():
        logits = refiner_model(x_t)
        pred_prob = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
    pred_mask = (pred_prob >= float(refiner_prob_thr)).astype(np.uint8)
    pred_mask_roi = cv2.resize(pred_mask, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)

    local_cnt = largest_contour_from_mask(pred_mask_roi.astype(np.uint8))
    if local_cnt is None:
        return final_contour, {
            "roi_xyxy": [int(x0), int(y0), int(x1), int(y1)],
            "mask_foreground_pixels": int(pred_mask_roi.sum()),
            "kept_original": True,
        }

    refined = local_cnt.astype(np.float32)
    refined[:, 0] += float(x0)
    refined[:, 1] += float(y0)
    if refined.shape[0] < 3:
        return final_contour, {
            "roi_xyxy": [int(x0), int(y0), int(x1), int(y1)],
            "mask_foreground_pixels": int(pred_mask_roi.sum()),
            "kept_original": True,
        }
    return refined, {
        "roi_xyxy": [int(x0), int(y0), int(x1), int(y1)],
        "mask_foreground_pixels": int(pred_mask_roi.sum()),
        "kept_original": False,
    }
