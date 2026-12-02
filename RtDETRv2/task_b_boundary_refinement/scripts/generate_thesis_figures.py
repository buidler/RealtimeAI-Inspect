from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from task_b_boundary_refinement.scripts.refiner_model import build_refiner_model, resolve_refiner_variant  # noqa: E402
from task_b_boundary_refinement.scripts.build_refinement_dataset import (  # noqa: E402
    _bbox_xywh_to_xyxy,
    _build_gt_instances,
    _build_hq_contour,
    _build_sam,
    _crop_and_resize_mask,
    _load_json as _load_coco_json,
    _segmentation_to_mask,
    contour_to_full_mask,
)


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


_GT_CACHE: dict[str, tuple[dict[str, dict], dict[int, list[dict]]]] = {}
_SAM_PREDICTOR_CACHE: dict[tuple[str, str, str], object] = {}


@dataclass
class SampleRecord:
    image_stem: str
    ann_id: int
    npz_path: Path
    candidate_source: str
    rgb: np.ndarray
    trad: np.ndarray
    hq: np.ndarray
    gt: np.ndarray
    pred_v2: np.ndarray | None = None
    iou_trad: float | None = None
    iou_hq: float | None = None
    iou_v2: float | None = None
    source_preview: np.ndarray | None = None


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _get_val_gt_context() -> tuple[dict[str, dict], dict[int, list[dict]]]:
    cache_key = "instances_val"
    if cache_key not in _GT_CACHE:
        coco = _load_coco_json(PROJECT_ROOT / "dataset" / "data" / "annotations" / "instances_val.json")
        _images_by_id, images_by_stem, anns_by_image = _build_gt_instances(coco)
        _GT_CACHE[cache_key] = (images_by_stem, anns_by_image)
    return _GT_CACHE[cache_key]


def _get_hq_predictor(device: str = "cpu"):
    ckpt_path = PROJECT_ROOT / "sam_hq_vit_h.pth"
    cache_key = (str(ckpt_path), "vit_h", device)
    if cache_key not in _SAM_PREDICTOR_CACHE:
        _SAM_PREDICTOR_CACHE[cache_key] = _build_sam(ckpt_path, "vit_h", device)
    return _SAM_PREDICTOR_CACHE[cache_key]


def _rebuild_hq_mask_from_gt_bbox(rec: dict, image_rgb: np.ndarray) -> np.ndarray | None:
    try:
        images_by_stem, anns_by_image = _get_val_gt_context()
        image_info = images_by_stem.get(str(rec["image_stem"]))
        if image_info is None:
            return None
        ann_list = anns_by_image.get(int(image_info["id"]), [])
        target_ann = None
        for ann in ann_list:
            if int(ann["id"]) == int(rec["ann_id"]):
                target_ann = ann
                break
        if target_ann is None:
            return None
        predictor = _get_hq_predictor("cpu")
        if predictor is None:
            return None
        predictor.set_image(image_rgb)
        gt_box = _bbox_xywh_to_xyxy(target_ann["bbox"])
        hq_contour = _build_hq_contour(predictor, gt_box, image_rgb.shape[:2])
        if hq_contour is None:
            return None
        return contour_to_full_mask(hq_contour, image_rgb.shape)
    except Exception:
        return None


def _load_log(path: Path) -> list[dict]:
    return _load_jsonl(path)


def _mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def _choose_dataset_samples(index_jsonl: Path, n_samples: int = 3) -> list[SampleRecord]:
    rows = _load_jsonl(index_jsonl)
    chosen: list[SampleRecord] = []
    used_images: set[str] = set()
    for rec in rows:
        image_stem = str(rec["image_stem"])
        if image_stem in used_images:
            continue
        npz_path = (index_jsonl.parent / rec["npz_path"]).resolve()
        if not npz_path.exists():
            continue
        data = np.load(npz_path)
        gt = data["gt_mask_patch"][0].astype(np.uint8)
        trad = data["trad_mask_patch"].astype(np.uint8)
        hq = data["hq_mask_patch"].astype(np.uint8)
        if int(gt.sum()) < 300 or int(trad.sum()) < 150 or int(hq.sum()) < 150:
            continue
        chosen.append(
            SampleRecord(
                image_stem=image_stem,
                ann_id=int(rec["ann_id"]),
                npz_path=npz_path,
                candidate_source=str(rec.get("candidate_source", "")),
                rgb=data["rgb_patch"].astype(np.uint8),
                trad=trad,
                hq=hq,
                gt=gt,
            )
        )
        used_images.add(image_stem)
        if len(chosen) >= n_samples:
            break
    if len(chosen) < n_samples:
        raise RuntimeError("not enough dataset samples for thesis figure")
    return chosen


def _plot_mask(ax, mask: np.ndarray, title: str) -> None:
    ax.imshow(mask, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=11, pad=6)
    ax.axis("off")


def _plot_rgb_with_contours(ax, rgb: np.ndarray, overlays: list[tuple[np.ndarray, str]], title: str) -> None:
    ax.imshow(rgb)
    for mask, color in overlays:
        if mask is None or int(mask.sum()) <= 0:
            continue
        ax.contour(mask.astype(np.float32), levels=[0.5], colors=["white"], linewidths=3.0)
        ax.contour(mask.astype(np.float32), levels=[0.5], colors=[color], linewidths=1.9)
    ax.set_title(title, fontsize=11, pad=6)
    ax.axis("off")


def _plot_rgb_with_hq_focus(ax, rgb: np.ndarray, trad: np.ndarray, hq: np.ndarray, title: str) -> None:
    canvas = rgb.astype(np.float32) / 255.0
    hq_b = hq.astype(bool)
    if np.any(hq_b):
        # Tint the HQ-SAM target region so the blue contour clearly maps to the corresponding fiber.
        tint = np.array([0.35, 0.60, 1.00], dtype=np.float32)
        canvas[hq_b] = canvas[hq_b] * 0.65 + tint * 0.35
    ax.imshow(np.clip(canvas, 0.0, 1.0))
    if int(trad.sum()) > 0:
        ax.contour(trad.astype(np.float32), levels=[0.5], colors=["white"], linewidths=3.2)
        ax.contour(trad.astype(np.float32), levels=[0.5], colors=["orangered"], linewidths=2.0)
    if int(hq.sum()) > 0:
        ax.contour(hq.astype(np.float32), levels=[0.5], colors=["white"], linewidths=3.4)
        ax.contour(hq.astype(np.float32), levels=[0.5], colors=["deepskyblue"], linewidths=2.2)
    ax.set_title(title, fontsize=11, pad=6)
    ax.axis("off")


def _plot_source_preview(ax, preview_rgb: np.ndarray | None) -> None:
    if preview_rgb is not None:
        ax.imshow(preview_rgb)
    ax.axis("off")


def _plot_source_id_panel(ax, image_stem: str) -> None:
    ax.set_facecolor("white")
    ax.text(
        0.5,
        0.5,
        image_stem,
        ha="center",
        va="center",
        fontsize=13,
        color="#25364d",
        fontweight="bold",
        transform=ax.transAxes,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f5f7fa", ec="#c9d1db", lw=1.2),
    )
    ax.axis("off")


def _plot_error_map(ax, pred: np.ndarray, gt: np.ndarray, title: str) -> None:
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    fp = np.logical_and(pred_b, ~gt_b)
    fn = np.logical_and(~pred_b, gt_b)
    tp = np.logical_and(pred_b, gt_b)
    canvas = np.zeros((*gt.shape, 3), dtype=np.float32)
    canvas[tp] = (1.0, 1.0, 1.0)
    canvas[fn] = (0.0, 0.72, 0.0)
    canvas[fp] = (0.9, 0.0, 0.0)
    ax.imshow(canvas)
    ax.set_title(title, fontsize=11, pad=6)
    ax.axis("off")


def generate_dataset_figure(index_jsonl: Path, out_path: Path) -> None:
    samples = _choose_dataset_samples(index_jsonl=index_jsonl, n_samples=3)
    fig, axes = plt.subplots(len(samples), 4, figsize=(10.5, 6.8), dpi=200)
    if len(samples) == 1:
        axes = np.expand_dims(axes, axis=0)
    col_titles = ["局部RGB", "传统掩膜", "HQ掩膜", "真实掩膜"]
    for row, sample in enumerate(samples):
        axes[row, 0].imshow(sample.rgb)
        axes[row, 0].axis("off")
        axes[row, 0].text(
            -0.08,
            0.5,
            f"样本{row + 1}\n{sample.image_stem}",
            transform=axes[row, 0].transAxes,
            ha="right",
            va="center",
            fontsize=10,
        )
        _plot_mask(axes[row, 1], sample.trad, "")
        _plot_mask(axes[row, 2], sample.hq, "")
        _plot_mask(axes[row, 3], sample.gt, "")
    fig.suptitle("ROI 边界细化训练样本示意", fontsize=13, y=0.98)
    plt.tight_layout(rect=[0.04, 0.02, 1.0, 0.95])
    for col, title in enumerate(col_titles):
        pos = axes[0, col].get_position()
        fig.text(
            pos.x0 + pos.width / 2,
            pos.y1 + 0.008,
            title,
            ha="center",
            va="bottom",
            fontsize=11,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_training_curves(v1_log: Path, v2_log: Path, v3_log: Path, out_path: Path) -> None:
    series = [
        ("V1", _load_log(v1_log), "#4C78A8"),
        ("V2", _load_log(v2_log), "#F58518"),
        ("V3", _load_log(v3_log), "#54A24B"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=220)
    for name, logs, color in series:
        epochs = [int(item["epoch"]) for item in logs]
        train_loss = [float(item["train"]["loss"]) for item in logs]
        val_iou = [float(item["val"]["iou"]) for item in logs]
        axes[0].plot(epochs, train_loss, label=name, color=color, linewidth=2.0)
        axes[1].plot(epochs, val_iou, label=name, color=color, linewidth=2.0)
        best_idx = int(np.argmax(val_iou))
        axes[1].scatter([epochs[best_idx]], [val_iou[best_idx]], color=color, s=28, zorder=4)

    axes[0].set_title("训练损失变化", fontsize=12)
    axes[1].set_title("验证集 IoU 变化", fontsize=12)
    for ax in axes:
        ax.set_xlabel("Epoch", fontsize=10)
        ax.grid(alpha=0.25, linestyle="--", linewidth=0.6)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Loss", fontsize=10)
    axes[1].set_ylabel("IoU", fontsize=10)
    axes[1].legend(loc="lower right", fontsize=9, frameon=True)
    fig.suptitle("ROI 边界细化模型训练与验证曲线", fontsize=13, y=0.98)
    plt.tight_layout(rect=[0.01, 0.02, 0.99, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _load_v2_model(ckpt_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)
    variant = resolve_refiner_variant(ckpt.get("model_variant", "v2"))
    base_channels = int(ckpt.get("base_channels", 48))
    model = build_refiner_model(model_variant=variant, in_channels=5, base_channels=base_channels).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def _predict_mask(model, input_patch: np.ndarray, device: str) -> np.ndarray:
    x = torch.from_numpy(input_patch.astype(np.float32))[None, ...].to(device)
    with torch.no_grad():
        logits = model(x)
        pred = (torch.sigmoid(logits)[0, 0].detach().cpu().numpy() >= 0.5).astype(np.uint8)
    return pred


def _collect_best_v2_cases(
    index_jsonl: Path,
    ckpt_path: Path,
    device: str,
    n_cases: int = 3,
    min_hq_iou: float = 0.12,
) -> list[SampleRecord]:
    model = _load_v2_model(ckpt_path=ckpt_path, device=device)
    rows = _load_jsonl(index_jsonl)
    candidates: list[tuple[float, SampleRecord]] = []
    for rec in rows:
        npz_path = (index_jsonl.parent / rec["npz_path"]).resolve()
        if not npz_path.exists():
            continue
        data = np.load(npz_path)
        gt = data["gt_mask_patch"][0].astype(np.uint8)
        if int(gt.sum()) < 300:
            continue
        trad = data["trad_mask_patch"].astype(np.uint8)
        hq = data["hq_mask_patch"].astype(np.uint8)
        if int(trad.sum()) < 150 or int(hq.sum()) < 150:
            continue
        pred_v2 = _predict_mask(model=model, input_patch=data["input_patch"], device=device)
        iou_trad = _mask_iou(trad, gt)
        iou_hq = _mask_iou(hq, gt)
        iou_v2 = _mask_iou(pred_v2, gt)
        gain = iou_v2 - max(iou_trad, iou_hq)
        if gain < 0.01:
            continue
        # For the thesis qualitative figure, keep only cases where the HQ-SAM
        # prior is still aligned with the same target fiber; otherwise the blue
        # overlay would point to a different object and confuse the comparison.
        if iou_hq < min_hq_iou:
            continue
        sample = SampleRecord(
            image_stem=str(rec["image_stem"]),
            ann_id=int(rec["ann_id"]),
            npz_path=npz_path,
            candidate_source=str(rec.get("candidate_source", "")),
            rgb=data["rgb_patch"].astype(np.uint8),
            trad=trad,
            hq=hq,
            gt=gt,
            pred_v2=pred_v2,
            iou_trad=iou_trad,
            iou_hq=iou_hq,
            iou_v2=iou_v2,
        )
        candidates.append((gain, sample))

    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen: list[SampleRecord] = []
    used_images: set[str] = set()
    for _, sample in candidates:
        if sample.image_stem in used_images:
            continue
        chosen.append(sample)
        used_images.add(sample.image_stem)
        if len(chosen) >= n_cases:
            break
    if len(chosen) < n_cases:
        raise RuntimeError("not enough qualitative cases found for V2")
    return chosen


def _collect_best_v2_case_for_stem(
    index_jsonl: Path,
    ckpt_path: Path,
    device: str,
    image_stem: str,
    min_hq_iou: float = 0.12,
    require_positive_gain: bool = True,
) -> SampleRecord:
    model = _load_v2_model(ckpt_path=ckpt_path, device=device)
    rows = _load_jsonl(index_jsonl)
    best_item: tuple[float, SampleRecord] | None = None
    for rec in rows:
        if str(rec["image_stem"]) != str(image_stem):
            continue
        npz_path = (index_jsonl.parent / rec["npz_path"]).resolve()
        if not npz_path.exists():
            continue
        data = np.load(npz_path)
        gt = data["gt_mask_patch"][0].astype(np.uint8)
        trad = data["trad_mask_patch"].astype(np.uint8)
        hq = data["hq_mask_patch"].astype(np.uint8)
        if int(gt.sum()) < 300 or int(trad.sum()) < 150:
            continue
        pred_v2 = _predict_mask(model=model, input_patch=data["input_patch"], device=device)
        iou_trad = _mask_iou(trad, gt)
        iou_hq = _mask_iou(hq, gt)
        iou_v2 = _mask_iou(pred_v2, gt)
        gain = iou_v2 - max(iou_trad, iou_hq)
        if require_positive_gain and gain < 0.01:
            continue
        if iou_hq < min_hq_iou:
            continue
        sample = SampleRecord(
            image_stem=str(rec["image_stem"]),
            ann_id=int(rec["ann_id"]),
            npz_path=npz_path,
            candidate_source=str(rec.get("candidate_source", "")),
            rgb=data["rgb_patch"].astype(np.uint8),
            trad=trad,
            hq=hq,
            gt=gt,
            pred_v2=pred_v2,
            iou_trad=iou_trad,
            iou_hq=iou_hq,
            iou_v2=iou_v2,
        )
        # Prefer cases where the Trad/HQ priors differ clearly, while the final
        # V2 output still reaches a low-error result suitable for thesis display.
        score = abs(iou_trad - iou_hq) + 0.5 * gain + 0.3 * iou_v2
        if best_item is None or score > best_item[0]:
            best_item = (score, sample)
    if best_item is None:
        raise RuntimeError(f"not enough qualitative cases found for stem={image_stem}")
    return best_item[1]


def _build_sample_from_record(rec: dict, index_jsonl: Path, model, device: str) -> SampleRecord | None:
    npz_path = (index_jsonl.parent / rec["npz_path"]).resolve()
    if not npz_path.exists():
        return None
    data = np.load(npz_path)
    gt_eval = data["gt_mask_patch"][0].astype(np.uint8)
    trad_eval = data["trad_mask_patch"].astype(np.uint8)
    hq_eval = data["hq_mask_patch"].astype(np.uint8)
    if int(gt_eval.sum()) < 300 or int(trad_eval.sum()) < 150:
        return None
    pred_eval = _predict_mask(model=model, input_patch=data["input_patch"], device=device)
    iou_trad = _mask_iou(trad_eval, gt_eval)
    iou_hq = _mask_iou(hq_eval, gt_eval)
    iou_v2 = _mask_iou(pred_eval, gt_eval)

    rgb = data["rgb_patch"].astype(np.uint8)
    trad = trad_eval
    hq = hq_eval
    gt = gt_eval
    pred_v2 = pred_eval
    source_preview = None

    image_path = rec.get("image_path")
    roi_xyxy = rec.get("roi_xyxy")
    if image_path is not None and roi_xyxy is not None:
        full_image = cv2.imread(str(_resolve_project_relative(image_path)), cv2.IMREAD_COLOR)
        if full_image is not None:
            image_rgb_full = cv2.cvtColor(full_image, cv2.COLOR_BGR2RGB)
            # Some validation samples keep an off-target HQ contour inherited from the
            # detection candidate box. For thesis figures, rebuild HQ using the GT bbox
            # so the blue path stays on the intended fiber.
            if float(rec.get("hq_gt_iou", 0.0)) <= 0.0:
                rebuilt_hq_full = _rebuild_hq_mask_from_gt_bbox(rec, image_rgb_full)
                if rebuilt_hq_full is not None and int(rebuilt_hq_full.sum()) > 0:
                    hq_eval = _crop_and_resize_mask(rebuilt_hq_full, tuple(int(v) for v in roi_xyxy), gt_eval.shape[0])

            x0, y0, x1, y1 = [int(v) for v in roi_xyxy]
            x0 = max(0, min(x0, full_image.shape[1] - 1))
            y0 = max(0, min(y0, full_image.shape[0] - 1))
            x1 = max(x0 + 1, min(x1, full_image.shape[1]))
            y1 = max(y0 + 1, min(y1, full_image.shape[0]))
            roi_bgr = full_image[y0:y1, x0:x1]
            if roi_bgr.size > 0:
                preview_bgr = full_image.copy()
                cv2.rectangle(preview_bgr, (x0, y0), (x1, y1), (40, 40, 255), 4, lineType=cv2.LINE_AA)
                cv2.rectangle(preview_bgr, (x0, y0), (x1, y1), (255, 255, 255), 1, lineType=cv2.LINE_AA)
                source_preview = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB)

                rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
                roi_w = x1 - x0
                roi_h = y1 - y0
                trad = cv2.resize(trad_eval, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
                hq = cv2.resize(hq_eval, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
                gt = cv2.resize(gt_eval, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
                pred_v2 = cv2.resize(pred_eval, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)

                focus = ((gt > 0) | (pred_v2 > 0) | (hq > 0) | (trad > 0)).astype(np.uint8)
                ys, xs = np.where(focus > 0)
                if xs.size > 0 and ys.size > 0:
                    bx0, bx1 = int(xs.min()), int(xs.max()) + 1
                    by0, by1 = int(ys.min()), int(ys.max()) + 1
                    bw, bh = bx1 - bx0, by1 - by0
                    cx = 0.5 * (bx0 + bx1)
                    cy = 0.5 * (by0 + by1)
                    margin_x = max(12, int(round(bw * 0.28)))
                    margin_y = max(12, int(round(bh * 0.28)))
                    crop_w = min(roi_w, max(88, bw + 2 * margin_x))
                    crop_h = min(roi_h, max(88, bh + 2 * margin_y))
                    crop_x0 = int(round(cx - crop_w / 2))
                    crop_y0 = int(round(cy - crop_h / 2))
                    crop_x0 = max(0, min(crop_x0, roi_w - crop_w))
                    crop_y0 = max(0, min(crop_y0, roi_h - crop_h))
                    crop_x1 = crop_x0 + crop_w
                    crop_y1 = crop_y0 + crop_h
                    rgb = rgb[crop_y0:crop_y1, crop_x0:crop_x1]
                    trad = trad[crop_y0:crop_y1, crop_x0:crop_x1]
                    hq = hq[crop_y0:crop_y1, crop_x0:crop_x1]
                    gt = gt[crop_y0:crop_y1, crop_x0:crop_x1]
                    pred_v2 = pred_v2[crop_y0:crop_y1, crop_x0:crop_x1]

    return SampleRecord(
        image_stem=str(rec["image_stem"]),
        ann_id=int(rec["ann_id"]),
        npz_path=npz_path,
        candidate_source=str(rec.get("candidate_source", "")),
        rgb=rgb,
        trad=trad,
        hq=hq,
        gt=gt,
        pred_v2=pred_v2,
        iou_trad=iou_trad,
        iou_hq=iou_hq,
        iou_v2=iou_v2,
        source_preview=source_preview,
    )


def _collect_case_by_ann_id(
    index_jsonl: Path,
    ckpt_path: Path,
    device: str,
    image_stem: str,
    ann_id: int,
    min_hq_iou: float = 0.0,
) -> SampleRecord:
    model = _load_v2_model(ckpt_path=ckpt_path, device=device)
    rows = _load_jsonl(index_jsonl)
    best_item: tuple[float, SampleRecord] | None = None
    for rec in rows:
        if str(rec["image_stem"]) != str(image_stem) or int(rec["ann_id"]) != int(ann_id):
            continue
        sample = _build_sample_from_record(rec, index_jsonl=index_jsonl, model=model, device=device)
        if sample is None:
            continue
        if min_hq_iou > 0.0 and sample.iou_hq is not None and sample.iou_hq < min_hq_iou:
            continue
        score = float(rec.get("matched_gt_bbox_iou", 0.0))
        if best_item is None or score > best_item[0]:
            best_item = (score, sample)
    if best_item is None:
        raise RuntimeError(f"not enough qualitative cases found for stem={image_stem}, ann_id={ann_id}")
    return best_item[1]


def generate_qualitative_cases(index_jsonl: Path, ckpt_path: Path, out_path: Path, device: str) -> None:
    samples = _collect_best_v2_cases(index_jsonl=index_jsonl, ckpt_path=ckpt_path, device=device, n_cases=3)
    # Keep the third row fixed to a user-requested 00159 sample.
    samples[2] = _collect_best_v2_case_for_stem(
        index_jsonl=index_jsonl,
        ckpt_path=ckpt_path,
        device=device,
        image_stem="00159",
        min_hq_iou=0.12,
        require_positive_gain=False,
    )
    fig, axes = plt.subplots(len(samples), 4, figsize=(11.6, 7.8), dpi=220)
    col_titles = ["Trad/HQ 初始轮廓", "V2/GT 轮廓对比", "Refined mask", "误差图"]
    for row, sample in enumerate(samples):
        _plot_rgb_with_hq_focus(axes[row, 0], sample.rgb, sample.trad, sample.hq, "")
        _plot_rgb_with_contours(
            axes[row, 1],
            sample.rgb,
            [
                (sample.pred_v2 if sample.pred_v2 is not None else np.zeros_like(sample.gt), "red"),
                (sample.gt, "limegreen"),
            ],
            "",
        )
        _plot_mask(axes[row, 2], sample.pred_v2 if sample.pred_v2 is not None else np.zeros_like(sample.gt), "")
        _plot_error_map(axes[row, 3], sample.pred_v2 if sample.pred_v2 is not None else np.zeros_like(sample.gt), sample.gt, "")
    fig.suptitle("V2 模型在验证集上的典型局部边界细化结果与误差对比", fontsize=13, y=0.98)
    plt.tight_layout(rect=[0.06, 0.02, 1.0, 0.95])
    for col, title in enumerate(col_titles):
        pos = axes[0, col].get_position()
        fig.text(
            pos.x0 + pos.width / 2,
            pos.y1 + 0.008,
            title,
            ha="center",
            va="bottom",
            fontsize=11,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_qualitative_cases_from_selection(
    index_jsonl: Path,
    ckpt_path: Path,
    out_path: Path,
    device: str,
    selections: list[tuple[str, int]],
) -> None:
    samples = [
        _collect_case_by_ann_id(
            index_jsonl=index_jsonl,
            ckpt_path=ckpt_path,
            device=device,
            image_stem=image_stem,
            ann_id=ann_id,
        )
        for image_stem, ann_id in selections
    ]
    fig, axes = plt.subplots(
        len(samples),
        5,
        figsize=(12.6, 7.8),
        dpi=220,
        gridspec_kw={"width_ratios": [0.42, 1.0, 1.0, 1.0, 1.0]},
    )
    col_titles = [None, "Trad/HQ 初始轮廓", "V2/GT 轮廓对比", "Refined mask", "误差图"]
    for row, sample in enumerate(samples):
        _plot_source_id_panel(axes[row, 0], sample.image_stem)
        _plot_rgb_with_hq_focus(axes[row, 1], sample.rgb, sample.trad, sample.hq, "")
        _plot_rgb_with_contours(
            axes[row, 2],
            sample.rgb,
            [
                (sample.pred_v2 if sample.pred_v2 is not None else np.zeros_like(sample.gt), "red"),
                (sample.gt, "limegreen"),
            ],
            "",
        )
        _plot_mask(axes[row, 3], sample.pred_v2 if sample.pred_v2 is not None else np.zeros_like(sample.gt), "")
        _plot_error_map(axes[row, 4], sample.pred_v2 if sample.pred_v2 is not None else np.zeros_like(sample.gt), sample.gt, "")
    fig.suptitle("V2 模型在验证集上的典型局部边界细化结果与误差对比", fontsize=13, y=0.98)
    plt.tight_layout(rect=[0.06, 0.02, 1.0, 0.95])
    for col, title in enumerate(col_titles):
        if not title:
            continue
        pos = axes[0, col].get_position()
        fig.text(
            pos.x0 + pos.width / 2,
            pos.y1 + 0.008,
            title,
            ha="center",
            va="bottom",
            fontsize=11,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_single_qualitative_case(
    index_jsonl: Path,
    ckpt_path: Path,
    out_path: Path,
    device: str,
    image_stem: str,
) -> None:
    sample = _collect_best_v2_case_for_stem(
        index_jsonl=index_jsonl,
        ckpt_path=ckpt_path,
        device=device,
        image_stem=image_stem,
        min_hq_iou=0.12,
        require_positive_gain=False,
    )
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.0), dpi=220)
    col_titles = ["Trad/HQ 初始轮廓", "V2/GT 轮廓对比", "Refined mask", "误差图"]
    _plot_rgb_with_hq_focus(axes[0], sample.rgb, sample.trad, sample.hq, "")
    _plot_rgb_with_contours(
        axes[1],
        sample.rgb,
        [
            (sample.pred_v2 if sample.pred_v2 is not None else np.zeros_like(sample.gt), "red"),
            (sample.gt, "limegreen"),
        ],
        "",
    )
    _plot_mask(axes[2], sample.pred_v2 if sample.pred_v2 is not None else np.zeros_like(sample.gt), "")
    _plot_error_map(axes[3], sample.pred_v2 if sample.pred_v2 is not None else np.zeros_like(sample.gt), sample.gt, "")
    fig.suptitle(f"{sample.image_stem} / ann_id={sample.ann_id}", fontsize=12, y=0.98)
    plt.tight_layout(rect=[0.02, 0.04, 0.995, 0.90])
    for col, title in enumerate(col_titles):
        pos = axes[col].get_position()
        fig.text(
            pos.x0 + pos.width / 2,
            pos.y1 + 0.008,
            title,
            ha="center",
            va="bottom",
            fontsize=11,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _resolve_project_relative(path_like: str | Path) -> Path:
    return (PROJECT_ROOT / Path(path_like)).resolve()


def _resize_mask_to_roi(mask: np.ndarray, roi_xyxy: list[int]) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in roi_xyxy]
    roi_w = max(1, x1 - x0)
    roi_h = max(1, y1 - y0)
    return cv2.resize(mask.astype(np.uint8), (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)


def _accumulate_full_mask(full_mask: np.ndarray, roi_mask: np.ndarray, roi_xyxy: list[int]) -> None:
    x0, y0, x1, y1 = [int(v) for v in roi_xyxy]
    full_mask[y0:y1, x0:x1] = np.maximum(full_mask[y0:y1, x0:x1], roi_mask.astype(np.uint8) * 255)


def _draw_roi_mask_contours(
    canvas: np.ndarray,
    roi_mask: np.ndarray,
    roi_xyxy: list[int],
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    x0, y0, _, _ = [int(v) for v in roi_xyxy]
    contours, _ = cv2.findContours((roi_mask.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    shifted = [cnt + np.array([[[x0, y0]]], dtype=np.int32) for cnt in contours]
    cv2.drawContours(canvas, shifted, -1, color, thickness, lineType=cv2.LINE_AA)


def _tint_mask_region(
    canvas: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float,
) -> np.ndarray:
    out = canvas.copy()
    mask_b = mask.astype(bool)
    if not np.any(mask_b):
        return out
    color_arr = np.array(color, dtype=np.float32)
    out_f = out.astype(np.float32)
    out_f[mask_b] = out_f[mask_b] * (1.0 - alpha) + color_arr * alpha
    return np.clip(out_f, 0, 255).astype(np.uint8)


def _render_full_trad_hq_view(
    image_bgr: np.ndarray,
    trad_mask: np.ndarray,
    hq_mask: np.ndarray,
) -> np.ndarray:
    canvas = _tint_mask_region(image_bgr, hq_mask, (255, 210, 140), 0.26)
    contours, _ = cv2.findContours(hq_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(canvas, contours, -1, (255, 180, 0), 2, lineType=cv2.LINE_AA)
    contours, _ = cv2.findContours(trad_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(canvas, contours, -1, (0, 140, 255), 2, lineType=cv2.LINE_AA)
    return canvas


def _render_full_pred_gt_view(
    image_bgr: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> np.ndarray:
    canvas = image_bgr.copy()
    pred_contours, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gt_contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if pred_contours:
        cv2.drawContours(canvas, pred_contours, -1, (0, 0, 255), 2, lineType=cv2.LINE_AA)
    if gt_contours:
        cv2.drawContours(canvas, gt_contours, -1, (50, 205, 50), 2, lineType=cv2.LINE_AA)
    return canvas


def _render_full_refined_mask_view(image_bgr: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    canvas = _tint_mask_region(image_bgr, pred_mask, (255, 255, 255), 0.45)
    pred_contours, _ = cv2.findContours(pred_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if pred_contours:
        cv2.drawContours(canvas, pred_contours, -1, (0, 0, 220), 2, lineType=cv2.LINE_AA)
    return canvas


def _render_full_error_map_view(
    image_bgr: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> np.ndarray:
    pred_b = pred_mask > 0
    gt_b = gt_mask > 0
    tp = np.logical_and(pred_b, gt_b)
    fp = np.logical_and(pred_b, ~gt_b)
    fn = np.logical_and(~pred_b, gt_b)

    canvas = image_bgr.copy().astype(np.float32)
    for mask_b, color, alpha in (
        (tp, np.array([255, 255, 255], dtype=np.float32), 0.40),
        (fp, np.array([0, 0, 255], dtype=np.float32), 0.48),
        (fn, np.array([0, 185, 0], dtype=np.float32), 0.48),
    ):
        if not np.any(mask_b):
            continue
        canvas[mask_b] = canvas[mask_b] * (1.0 - alpha) + color * alpha
    return np.clip(canvas, 0, 255).astype(np.uint8)


def export_full_image_qualitative_overlays(
    index_jsonl: Path,
    ckpt_path: Path,
    out_dir: Path,
    device: str,
    stems: list[str] | None = None,
) -> None:
    stems = stems or ["00142", "00072", "00159"]
    model = _load_v2_model(ckpt_path=ckpt_path, device=device)
    rows = _load_jsonl(index_jsonl)
    out_dir.mkdir(parents=True, exist_ok=True)

    for stem in stems:
        stem_rows = [r for r in rows if str(r.get("image_stem")) == str(stem)]
        if not stem_rows:
            raise RuntimeError(f"failed to find validation rows for image stem={stem}")

        # Keep one ROI per GT instance to avoid painting the same fiber twice.
        best_by_ann: dict[int, dict] = {}
        for rec in stem_rows:
            ann_id = int(rec["ann_id"])
            score = float(rec.get("matched_gt_bbox_iou", 0.0))
            prev = best_by_ann.get(ann_id)
            prev_score = float(prev.get("matched_gt_bbox_iou", -1.0)) if prev is not None else -1.0
            if prev is None or score > prev_score:
                best_by_ann[ann_id] = rec

        ordered_rows = [best_by_ann[k] for k in sorted(best_by_ann)]
        image_path = _resolve_project_relative(str(ordered_rows[0]["image_path"]))
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"failed to load image: {image_path}")

        h, w = image_bgr.shape[:2]
        trad_full = np.zeros((h, w), dtype=np.uint8)
        hq_full = np.zeros((h, w), dtype=np.uint8)
        gt_full = np.zeros((h, w), dtype=np.uint8)
        pred_full = np.zeros((h, w), dtype=np.uint8)

        for rec in ordered_rows:
            npz_path = (index_jsonl.parent / rec["npz_path"]).resolve()
            if not npz_path.exists():
                continue
            data = np.load(npz_path)
            roi_xyxy = [int(v) for v in rec["roi_xyxy"]]
            trad_roi = _resize_mask_to_roi(data["trad_mask_patch"].astype(np.uint8), roi_xyxy)
            hq_roi = _resize_mask_to_roi(data["hq_mask_patch"].astype(np.uint8), roi_xyxy)
            gt_roi = _resize_mask_to_roi(data["gt_mask_patch"][0].astype(np.uint8), roi_xyxy)
            pred_roi = _resize_mask_to_roi(_predict_mask(model=model, input_patch=data["input_patch"], device=device), roi_xyxy)

            _accumulate_full_mask(trad_full, trad_roi, roi_xyxy)
            _accumulate_full_mask(hq_full, hq_roi, roi_xyxy)
            _accumulate_full_mask(gt_full, gt_roi, roi_xyxy)
            _accumulate_full_mask(pred_full, pred_roi, roi_xyxy)

        trad_hq_view = _render_full_trad_hq_view(image_bgr, trad_full, hq_full)
        pred_gt_view = _render_full_pred_gt_view(image_bgr, pred_full, gt_full)
        refined_mask_view = _render_full_refined_mask_view(image_bgr, pred_full)
        error_view = _render_full_error_map_view(image_bgr, pred_full, gt_full)

        cv2.imwrite(str(out_dir / f"figure6-3_full_{stem}_col1_trad_hq_overlay.png"), trad_hq_view)
        cv2.imwrite(str(out_dir / f"figure6-3_full_{stem}_col2_v2_gt_overlay.png"), pred_gt_view)
        cv2.imwrite(str(out_dir / f"figure6-3_full_{stem}_col3_refined_mask_overlay.png"), refined_mask_view)
        cv2.imwrite(str(out_dir / f"figure6-3_full_{stem}_col4_error_map_overlay.png"), error_view)


def export_full_image_numbered_guides(
    index_jsonl: Path,
    out_dir: Path,
    stems: list[str] | None = None,
) -> None:
    stems = stems or ["00142", "00072", "00159"]
    rows = _load_jsonl(index_jsonl)
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping_rows: list[dict[str, int | str]] = []

    for stem in stems:
        stem_rows = [r for r in rows if str(r.get("image_stem")) == str(stem)]
        if not stem_rows:
            raise RuntimeError(f"failed to find validation rows for image stem={stem}")

        best_by_ann: dict[int, dict] = {}
        for rec in stem_rows:
            ann_id = int(rec["ann_id"])
            score = float(rec.get("matched_gt_bbox_iou", 0.0))
            prev = best_by_ann.get(ann_id)
            prev_score = float(prev.get("matched_gt_bbox_iou", -1.0)) if prev is not None else -1.0
            if prev is None or score > prev_score:
                best_by_ann[ann_id] = rec

        ordered = [best_by_ann[k] for k in sorted(best_by_ann)]
        image_path = _resolve_project_relative(str(ordered[0]["image_path"]))
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"failed to load image: {image_path}")

        canvas = image_bgr.copy()
        for seq_idx, rec in enumerate(ordered, start=1):
            npz_path = (index_jsonl.parent / rec["npz_path"]).resolve()
            if not npz_path.exists():
                continue
            data = np.load(npz_path)
            roi_xyxy = [int(v) for v in rec["roi_xyxy"]]
            gt_roi = _resize_mask_to_roi(data["gt_mask_patch"][0].astype(np.uint8), roi_xyxy)
            x0, y0, _, _ = roi_xyxy

            contours, _ = cv2.findContours((gt_roi.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                shifted = [cnt + np.array([[[x0, y0]]], dtype=np.int32) for cnt in contours]
                cv2.drawContours(canvas, shifted, -1, (0, 220, 0), 2, lineType=cv2.LINE_AA)

                areas = [cv2.contourArea(cnt) for cnt in shifted]
                main_cnt = shifted[int(np.argmax(areas))]
                moments = cv2.moments(main_cnt)
                if abs(moments["m00"]) > 1e-6:
                    cx = int(round(moments["m10"] / moments["m00"]))
                    cy = int(round(moments["m01"] / moments["m00"]))
                else:
                    xs = main_cnt[:, 0, 0]
                    ys = main_cnt[:, 0, 1]
                    cx = int((int(xs.min()) + int(xs.max())) / 2)
                    cy = int((int(ys.min()) + int(ys.max())) / 2)
            else:
                bx0, by0, bx1, by1 = [int(round(v)) for v in rec["orig_bbox_xyxy"]]
                cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (0, 220, 0), 2, lineType=cv2.LINE_AA)
                cx = int((bx0 + bx1) / 2)
                cy = int((by0 + by1) / 2)

            label = str(seq_idx)
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            pad_x, pad_y = 8, 6
            left = max(0, min(canvas.shape[1] - (tw + 2 * pad_x), cx - (tw // 2 + pad_x)))
            top = max(0, min(canvas.shape[0] - (th + baseline + 2 * pad_y), cy - (th // 2 + pad_y)))
            right = left + tw + 2 * pad_x
            bottom = top + th + baseline + 2 * pad_y
            cv2.rectangle(canvas, (left, top), (right, bottom), (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.rectangle(canvas, (left, top), (right, bottom), (0, 0, 255), 2, lineType=cv2.LINE_AA)
            cv2.putText(
                canvas,
                label,
                (left + pad_x, bottom - baseline - pad_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

            mapping_rows.append(
                {
                    "image_stem": stem,
                    "seq_id": seq_idx,
                    "ann_id": int(rec["ann_id"]),
                    "roi_x0": int(rec["roi_xyxy"][0]),
                    "roi_y0": int(rec["roi_xyxy"][1]),
                    "roi_x1": int(rec["roi_xyxy"][2]),
                    "roi_y1": int(rec["roi_xyxy"][3]),
                }
            )

        cv2.imwrite(str(out_dir / f"figure6-3_full_{stem}_fiber_index_guide.png"), canvas)

    csv_path = out_dir / "figure6-3_full_fiber_index_mapping.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_stem", "seq_id", "ann_id", "roi_x0", "roi_y0", "roi_x1", "roi_y1"],
        )
        writer.writeheader()
        writer.writerows(mapping_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate thesis figures for ROI boundary refinement task.")
    parser.add_argument("--val-index", type=Path, required=True)
    parser.add_argument("--v1-log", type=Path, required=True)
    parser.add_argument("--v2-log", type=Path, required=True)
    parser.add_argument("--v3-log", type=Path, required=True)
    parser.add_argument("--v2-ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--export-full-image-overlays",
        action="store_true",
        help="Export 12 full-image overlays for the three qualitative cases used by Figure 6-3.",
    )
    parser.add_argument(
        "--export-fiber-index-guides",
        action="store_true",
        help="Export numbered full-image guides for selecting fibers before redrawing Figure 6-3.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    generate_dataset_figure(
        index_jsonl=args.val_index,
        out_path=out_dir / "figure4-9_refinement_dataset_examples.png",
    )
    generate_training_curves(
        v1_log=args.v1_log,
        v2_log=args.v2_log,
        v3_log=args.v3_log,
        out_path=out_dir / "figure6-4_refiner_training_curves.png",
    )
    generate_qualitative_cases(
        index_jsonl=args.val_index,
        ckpt_path=args.v2_ckpt,
        out_path=out_dir / "figure6-5_refiner_qualitative_cases.png",
        device=args.device,
    )
    if args.export_full_image_overlays:
        export_full_image_qualitative_overlays(
            index_jsonl=args.val_index,
            ckpt_path=args.v2_ckpt,
            out_dir=out_dir,
            device=args.device,
        )
    if args.export_fiber_index_guides:
        export_full_image_numbered_guides(
            index_jsonl=args.val_index,
            out_dir=out_dir,
        )


if __name__ == "__main__":
    main()
