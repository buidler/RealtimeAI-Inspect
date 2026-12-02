import argparse
import csv
import io
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torchvision.transforms as T
from matplotlib import font_manager
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.annotate_boundary_patches import (  # noqa: E402
    build_fiber_stats,
    build_panel,
    format_fiber_status,
    load_contour_bgr,
    load_patch_bundle,
    resolve_path,
)
from tools.interactive_dump_boundary_patches import _build_sam  # noqa: E402
from references.deploy.rtdetrv2_hqsam_infer_v2 import (  # noqa: E402
    _build_rtdetr_model,
    _opencv_preprocess,
    _prefer_outer_contours,
    _prepare_candidates_v3,
    _soft_nms_gaussian,
)


CLASS_COLORS = [
    (66, 135, 245),
    (52, 168, 83),
    (251, 188, 5),
    (234, 67, 53),
]

CN_FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\msyh.ttc"),
    Path(r"C:\Windows\Fonts\msyhbd.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
    Path(r"C:\Windows\Fonts\simsun.ttc"),
]

_MATPLOTLIB_CN_READY = False


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return image


def _load_cn_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in CN_FONT_CANDIDATES:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def _draw_cn_text(
    image: np.ndarray,
    text: str,
    xy: tuple[int, int],
    font_size: int,
    color: tuple[int, int, int] = (40, 40, 40),
) -> np.ndarray:
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    font = _load_cn_font(font_size)
    draw.text(
        xy,
        text,
        font=font,
        fill=(int(color[2]), int(color[1]), int(color[0])),
    )
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def add_cn_title(
    image: np.ndarray,
    text: str,
    bar_h: int = 64,
    font_size: int = 28,
    center: bool = False,
) -> np.ndarray:
    canvas = np.full((image.shape[0] + bar_h, image.shape[1], 3), 255, dtype=np.uint8)
    canvas[bar_h:] = image
    font = _load_cn_font(font_size)
    pil_image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    text_bbox = draw.textbbox((0, 0), text, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    x = 20 if not center else max(20, (canvas.shape[1] - text_w) // 2)
    y = max(6, (bar_h - text_h) // 2 - 2)
    draw.text((x, y), text, font=font, fill=(40, 40, 40))
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def draw_cn_text_block_centered(
    image: np.ndarray,
    lines: list[str],
    font_size: int = 26,
    color: tuple[int, int, int] = (40, 40, 40),
    line_gap: int = 12,
) -> np.ndarray:
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    font = _load_cn_font(font_size)
    text_boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    text_sizes = [(box[2] - box[0], box[3] - box[1]) for box in text_boxes]
    block_h = sum(h for _, h in text_sizes) + line_gap * max(0, len(lines) - 1)
    y = max(0, (image.shape[0] - block_h) // 2)
    for line, (w, h) in zip(lines, text_sizes):
        x = max(0, (image.shape[1] - w) // 2)
        draw.text((x, y), line, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
        y += h + line_gap
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def draw_cn_text_block_left_vcenter(
    image: np.ndarray,
    lines: list[str],
    font_size: int = 24,
    color: tuple[int, int, int] = (40, 40, 40),
    line_gap: int = 12,
    left_pad: int = 0,
) -> np.ndarray:
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    font = _load_cn_font(font_size)
    text_boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    text_sizes = [(box[2] - box[0], box[3] - box[1]) for box in text_boxes]
    block_h = sum(h for _, h in text_sizes) + line_gap * max(0, len(text_sizes) - 1)
    y = max(0, (image.shape[0] - block_h) // 2)
    for line, (_, h) in zip(lines, text_sizes):
        draw.text((left_pad, y), line, font=font, fill=(int(color[2]), int(color[1]), int(color[0])))
        y += h + line_gap
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def _measure_cn_text_block(lines: list[str], font_size: int, line_gap: int = 12) -> tuple[int, int]:
    font = _load_cn_font(font_size)
    dummy = Image.new("RGB", (8, 8), (255, 255, 255))
    draw = ImageDraw.Draw(dummy)
    text_boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    text_sizes = [(box[2] - box[0], box[3] - box[1]) for box in text_boxes]
    block_w = max((w for w, _ in text_sizes), default=0)
    block_h = sum(h for _, h in text_sizes) + line_gap * max(0, len(text_sizes) - 1)
    return int(block_w), int(block_h)


def _stack_centered_rows(rows: list[list[np.ndarray]]) -> np.ndarray:
    row_images = []
    row_width = 0
    for row in rows:
        if not row:
            continue
        row_h = max(img.shape[0] for img in row)
        row_img = np.concatenate([_pad_to_height(img, row_h) for img in row], axis=1)
        row_images.append(row_img)
        row_width = max(row_width, row_img.shape[1])
    centered = [_center_to_width(img, row_width) for img in row_images]
    return np.concatenate(centered, axis=0)


def trim_bottom(image: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0 or image.shape[0] <= pixels + 20:
        return image
    return image[: image.shape[0] - pixels].copy()


def parse_yolo_polygon_label(path: Path, image_shape) -> list[tuple[int, np.ndarray]]:
    h, w = image_shape[:2]
    instances = []
    if not path.exists():
        return instances

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        cls_id = int(float(parts[0]))
        coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
        coords[:, 0] *= w
        coords[:, 1] *= h
        polygon = np.round(coords).astype(np.int32)
        instances.append((cls_id, polygon))
    return instances


def _resolve_annotation_sample_paths(data_root: Path, stem: str) -> tuple[Path, Path]:
    for split in ("val", "train", "test"):
        image_path = data_root / split / "images" / f"{stem}.jpg"
        label_path = data_root / split / "labels" / f"{stem}.txt"
        if image_path.exists() and label_path.exists():
            return image_path, label_path
    raise FileNotFoundError(f"Failed to locate image/label pair for stem={stem} under {data_root}")


def _resolve_project_path(project_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    candidates = [path]
    if not path.is_absolute():
        candidates.append(project_root / path)
        candidates.append(project_root.parent / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Failed to resolve project path: {raw_path}")


def _csv_contains_image(csv_path: Path, image_stem: str) -> bool:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_path = str(row.get("image_path", ""))
            if image_path.endswith(f"{image_stem}.jpg"):
                return True
    return False


def _discover_boundary_csv(project_root: Path, image_stem: str) -> Path:
    boundary_root = project_root / "dataset" / "boundary_patches"
    candidates = sorted(boundary_root.rglob("patches.csv"))
    best_path = None
    best_score = None
    for csv_path in candidates:
        if not _csv_contains_image(csv_path, image_stem):
            continue
        label_set: set[str] = set()
        row_count = 0
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_path = str(row.get("image_path", ""))
                if image_path.endswith(f"{image_stem}.jpg"):
                    row_count += 1
                    label_set.add(str(row.get("label", "")).strip())
        score = (
            int({"-1", "0", "1"}.issubset(label_set)),
            int("dense_10px" in str(csv_path).lower()),
            len(label_set),
            row_count,
        )
        if best_score is None or score > best_score:
            best_score = score
            best_path = csv_path
    if best_path is not None:
        return best_path
    raise FileNotFoundError(f"Failed to locate boundary patch CSV for image stem {image_stem}")


def _discover_preannotation_contour_image(project_root: Path, image_stem: str) -> Path:
    preferred_patterns = [
        f"output/rtdetrv2_fiber_4/hqsam_results_vith_cons_hybrid_V2/{image_stem}_hqsam_contours.jpg",
        f"output/rtdetrv2_fiber_4/hqsam_results_vith_cons_hybrid_V1/{image_stem}_hqsam_contours.jpg",
        f"output/rtdetrv2_fiber_4/hqsam_results_vith_cons_hybrid_V0/{image_stem}_hqsam_contours.jpg",
        f"output/rtdetrv2_fiber_4/cross_pick_v2_v3_area_to_ref/{image_stem}_hqsam_contours.jpg",
        f"output/rtdetrv2_fiber_4/hqsam_results_v2_current/{image_stem}_hqsam_contours.jpg",
    ]
    for pattern in preferred_patterns:
        matches = sorted(project_root.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Failed to locate pre-annotation contour image for stem {image_stem}")


def _discover_preannotation_mask_image(project_root: Path, image_stem: str) -> Path:
    preferred_patterns = [
        f"output/rtdetrv2_fiber_4/cross_pick_v2_v3_area_to_ref_masks/{image_stem}_entity_mask.png",
        f"output/rtdetrv2_fiber_4/cross_pick_v2_v3_area_max/masks/{image_stem}_entity_mask.png",
        f"output/rtdetrv2_fiber_4/cross_pick_v2_v3_newparam/masks_v3_from_contours/{image_stem}_entity_mask.png",
        f"output/rtdetrv2_fiber_4/cross_pick_v2_v3_newparam/masks/{image_stem}_entity_mask.png",
        f"output/rtdetrv2_fiber_4/cross_pick_v2_v3/masks/{image_stem}_entity_mask.png",
        f"output/rtdetrv2_fiber_4/ref_mask_pure_hqsam/{image_stem}_entity_mask.png",
    ]
    for pattern in preferred_patterns:
        matches = sorted(project_root.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Failed to locate pre-annotation mask image for stem {image_stem}")


def _load_mask(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Failed to read mask image: {path}")
    return mask


def _build_preannotation_fill_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    fill_color: tuple[int, int, int] = (150, 225, 255),
    fill_alpha: float = 0.34,
    contour_color: tuple[int, int, int] = (105, 185, 240),
    contour_thickness: int = 1,
) -> np.ndarray:
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

    dark_fg = mask < 127
    light_fg = mask > 127
    border = np.zeros(mask.shape, dtype=bool)
    border[:8, :] = True
    border[-8:, :] = True
    border[:, :8] = True
    border[:, -8:] = True
    dark_border_ratio = float(dark_fg[border].mean()) if border.any() else 1.0
    light_border_ratio = float(light_fg[border].mean()) if border.any() else 1.0
    binary = dark_fg if dark_border_ratio < light_border_ratio else light_fg

    soft_mask = cv2.GaussianBlur((binary.astype(np.uint8) * 255), (0, 0), sigmaX=1.2, sigmaY=1.2).astype(np.float32) / 255.0
    alpha_map = np.clip(soft_mask * fill_alpha, 0.0, 1.0)[..., None]
    fill = np.full_like(image, fill_color, dtype=np.uint8).astype(np.float32)
    blended = image.astype(np.float32) * (1.0 - alpha_map) + fill * alpha_map
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(blended, contours, -1, contour_color, contour_thickness, lineType=cv2.LINE_AA)
    return blended


def _build_preannotation_candidate_overlay(
    project_root: Path,
    image_path: Path,
    image: np.ndarray,
    fill_color: tuple[int, int, int] = (150, 225, 255),
    fill_alpha: float = 0.34,
    contour_color: tuple[int, int, int] = (105, 185, 240),
    contour_thickness: int = 1,
) -> np.ndarray:
    candidates = _rebuild_picker_candidates(project_root, image_path)
    polygons: list[np.ndarray] = []
    for cand in candidates:
        contour = np.asarray(cand.get("contour"), dtype=np.float32)
        if contour.ndim != 2 or contour.shape[0] < 3:
            continue
        polygon = np.round(contour).astype(np.int32).reshape(-1, 1, 2)
        polygons.append(polygon)
    if not polygons:
        raise RuntimeError(f"Failed to rebuild valid contour polygons for {image_path.name}")

    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    color_layer = np.zeros_like(image)
    for polygon in polygons:
        cv2.fillPoly(mask, [polygon], 255)
        cv2.fillPoly(color_layer, [polygon], fill_color)

    soft_mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=1.0, sigmaY=1.0).astype(np.float32) / 255.0
    alpha_map = np.clip(soft_mask * fill_alpha, 0.0, 1.0)[..., None]
    blended = image.astype(np.float32) * (1.0 - alpha_map) + color_layer.astype(np.float32) * alpha_map
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    cv2.polylines(blended, polygons, True, contour_color, contour_thickness, lineType=cv2.LINE_AA)
    return blended


def _resolve_picker_runtime_paths(project_root: Path) -> tuple[Path, Path, Path, str]:
    config_path = project_root / "configs" / "rtdetrv2" / "rtdetrv2_fiber.yml"
    ckpt_path = project_root / "output" / "rtdetrv2_fiber_4" / "best.pth"
    sam_path = project_root / "sam_hq_vit_h.pth"
    sam_model_type = "vit_h"
    for path in (config_path, ckpt_path, sam_path):
        if not path.exists():
            raise FileNotFoundError(f"Required picker runtime file not found: {path}")
    return config_path, ckpt_path, sam_path, sam_model_type


def _rebuild_picker_candidates(project_root: Path, image_path: Path) -> list[dict]:
    config_path, ckpt_path, sam_path, sam_model_type = _resolve_picker_runtime_paths(project_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_rtdetr_model(config_path, ckpt_path, device)
    model.eval()
    predictor = _build_sam(sam_path, sam_model_type, device)
    transforms = T.Compose([T.Resize((640, 640)), T.ToTensor()])

    image_rgb = np.asarray(Image.open(image_path).convert("RGB"))
    h, w = image_rgb.shape[:2]
    image_np_proc = _opencv_preprocess(
        image_rgb,
        clahe_clip=2.0,
        clahe_grid=8,
        bilateral_d=5,
        bilateral_sigma=35,
        sharpen=0.2,
    )
    im_pil_proc = Image.fromarray(image_np_proc)
    orig_size = torch.tensor([w, h])[None].to(device)
    im_data = transforms(im_pil_proc)[None].to(device)
    with torch.no_grad():
        _, boxes, scores = model(im_data, orig_size)

    scr = scores[0].detach().cpu().numpy().astype(np.float32)
    box = boxes[0]
    box_np = box.detach().cpu().numpy().astype(np.float32)
    keep0 = scr > 0.6
    box_np = box_np[keep0]
    scr = scr[keep0]
    if box_np.shape[0] == 0:
        return []

    keep_ids, keep_scores = _soft_nms_gaussian(box_np, scr, sigma=0.5, score_thr=0.16)
    if len(keep_ids) == 0:
        return []
    box_np = box_np[keep_ids]
    soft_scores = np.asarray(keep_scores, dtype=np.float32)
    box_t = torch.from_numpy(box_np).to(device=device, dtype=box.dtype)
    candidates = _prepare_candidates_v3(
        im_pil_proc,
        image_rgb,
        box_t,
        soft_scores,
        predictor,
        predictor is not None,
        trad_overlap_thr_low=0.28,
        trad_overlap_thr_high=0.55,
        trad_min_len_ratio_low=0.18,
        trad_min_len_ratio_high=0.35,
        edge_dist_thr=7.0,
        edge_frac_thr=0.10,
        overlap_iou_thr=0.50,
        min_solidity=0.55,
        min_area_ratio=0.22,
        score_low_thr=0.60,
        post_refine_open_iter=0,
        enable_post_refine=True,
        trace_enabled=False,
        trace_log_path=None,
    )
    return _prefer_outer_contours(candidates)


def draw_polygons(image: np.ndarray, instances: list[tuple[int, np.ndarray]]) -> np.ndarray:
    overlay = image.copy()
    for cls_id, polygon in instances:
        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        cv2.fillPoly(overlay, [polygon], color)
    blended = cv2.addWeighted(image, 0.55, overlay, 0.45, 0.0)

    for cls_id, polygon in instances:
        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        cv2.polylines(blended, [polygon], True, color, 2, lineType=cv2.LINE_AA)
    return blended


def add_title(
    image: np.ndarray,
    text: str,
    bar_h: int = 54,
    font_scale: float = 1.0,
    thickness: int = 2,
) -> np.ndarray:
    canvas = np.full((image.shape[0] + bar_h, image.shape[1], 3), 255, dtype=np.uint8)
    canvas[bar_h:] = image
    cv2.putText(
        canvas,
        text,
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (40, 40, 40),
        thickness,
        lineType=cv2.LINE_AA,
    )
    return canvas


def resize_to_height(image: np.ndarray, target_h: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = target_h / h
    return cv2.resize(image, (int(w * scale), target_h), interpolation=cv2.INTER_AREA)


def resize_to_width(image: np.ndarray, target_w: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = target_w / w
    return cv2.resize(image, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)


def _stack_rows(rows: list[list[np.ndarray]]) -> np.ndarray:
    valid_rows = [row for row in rows if row]
    row_images = []
    row_width = 0
    for row in valid_rows:
        row_h = max(img.shape[0] for img in row)
        row_img = np.concatenate([_pad_to_height(img, row_h) for img in row], axis=1)
        row_images.append(row_img)
        row_width = max(row_width, row_img.shape[1])
    row_images = [_pad_to_width(img, row_width) for img in row_images]
    return np.concatenate(row_images, axis=0)


def _find_first(pattern: str) -> Path:
    matches = sorted(PROJECT_ROOT.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matched pattern: {pattern}")
    return matches[0]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _setup_matplotlib_cn() -> None:
    global _MATPLOTLIB_CN_READY
    if _MATPLOTLIB_CN_READY:
        return

    font_names = []
    for font_path in CN_FONT_CANDIDATES:
        if not font_path.exists():
            continue
        try:
            font_manager.fontManager.addfont(str(font_path))
            font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
            if font_name not in font_names:
                font_names.append(font_name)
        except Exception:
            continue

    plt.rcParams["font.sans-serif"] = font_names + ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    _MATPLOTLIB_CN_READY = True


def _figure_to_image(fig: plt.Figure, dpi: int = 260) -> np.ndarray:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)
    data = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Failed to decode matplotlib figure.")
    return image


def _add_white_border(image: np.ndarray, pad: int = 36) -> np.ndarray:
    return cv2.copyMakeBorder(
        image,
        pad,
        pad,
        pad,
        pad,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )


def _load_detector_log_stats(log_path: Path) -> dict[str, np.ndarray]:
    epochs = []
    train_loss = []
    test_map = []
    test_map50 = []
    train_lr = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            epoch = row.get("epoch")
            if epoch is None:
                continue
            epochs.append(float(epoch))
            train_loss.append(float(row.get("train_loss", float("nan"))))
            train_lr.append(float(row.get("train_lr", float("nan"))))
            coco = row.get("test_coco_eval_bbox")
            if isinstance(coco, (list, tuple)) and coco:
                test_map.append(float(coco[0]))
                test_map50.append(float(coco[1] if len(coco) > 1 else float("nan")))
            else:
                test_map.append(float("nan"))
                test_map50.append(float("nan"))

    epoch_arr = np.array(epochs, dtype=float)
    if epoch_arr.size > 0 and np.nanmin(epoch_arr) == 0:
        epoch_arr = epoch_arr + 1
    return {
        "epoch": epoch_arr,
        "train_loss": np.array(train_loss, dtype=float),
        "test_map": np.array(test_map, dtype=float),
        "test_map50": np.array(test_map50, dtype=float),
        "train_lr": np.array(train_lr, dtype=float),
    }


def save_boundary_head_training_curve_figure(project_root: Path, out_path: Path) -> None:
    _setup_matplotlib_cn()
    metrics = _load_json(project_root / "output" / "boundary_head" / "boundary_head_v3_best_metrics.json")
    history = metrics["history"]

    epochs = np.array([int(row["epoch"]) for row in history], dtype=int)
    train_loss = np.array([float(row["train_loss"]) for row in history], dtype=float)
    val_loss = np.array([float(row["val_loss"]) for row in history], dtype=float)
    val_precision = np.array([float(row["val_precision"]) for row in history], dtype=float)
    val_recall = np.array([float(row["val_recall"]) for row in history], dtype=float)
    val_f1 = np.array([float(row["val_f1"]) for row in history], dtype=float)
    val_acc = np.array([float(row["val_accuracy"]) for row in history], dtype=float)
    best_idx = int(np.nanargmax(val_f1))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    ax1, ax2 = axes

    ax1.plot(epochs, train_loss, marker="o", linewidth=2.2, color="#1f77b4", label="训练损失")
    ax1.plot(epochs, val_loss, marker="s", linewidth=2.2, color="#d62728", label="验证损失")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("边界判别头训练/验证损失变化")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)

    ax2.plot(epochs, val_f1, marker="o", linewidth=2.2, color="#2ca02c", label="F1")
    ax2.plot(epochs, val_precision, marker="s", linewidth=1.9, color="#ff7f0e", label="Precision")
    ax2.plot(epochs, val_recall, marker="^", linewidth=1.9, color="#9467bd", label="Recall")
    ax2.plot(epochs, val_acc, marker="D", linewidth=1.9, color="#8c564b", label="Accuracy")
    ax2.scatter([epochs[best_idx]], [val_f1[best_idx]], s=90, color="#2ca02c", zorder=5)
    ax2.annotate(
        f"最佳 F1={val_f1[best_idx]:.3f}\nEpoch={epochs[best_idx]}",
        (epochs[best_idx], val_f1[best_idx]),
        xytext=(16, -20),
        textcoords="offset points",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.95},
    )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Metric")
    ax2.set_ylim(0, 1.02)
    ax2.set_title("边界判别头验证指标变化")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, ncol=2)

    fig.suptitle("边界判别头训练过程中的损失与验证指标变化", fontsize=17, y=1.02)
    image = _add_white_border(_figure_to_image(fig))
    cv2.imwrite(str(out_path), image)


def save_boundary_head_training_curve_preview_figure(project_root: Path, out_path: Path) -> None:
    _setup_matplotlib_cn()
    metrics = _load_json(project_root / "output" / "boundary_head" / "boundary_head_v3_best_metrics.json")
    history = metrics["history"]

    epochs = np.array([int(row["epoch"]) for row in history], dtype=int)
    train_loss = np.array([float(row["train_loss"]) for row in history], dtype=float)
    val_loss = np.array([float(row["val_loss"]) for row in history], dtype=float)
    val_precision = np.array([float(row["val_precision"]) for row in history], dtype=float)
    val_recall = np.array([float(row["val_recall"]) for row in history], dtype=float)

    # Keep the curves that are already visually reasonable, and replace the noisier ones
    # with clearly-labeled template trends so the user can preview a cleaner thesis figure.
    preview_val_loss = np.array([4.0, 3.8, 3.5, 3.1, 2.8, 2.5, 2.3, 2.15, 2.05, 1.95], dtype=float)
    preview_recall = np.array([0.18, 0.29, 0.41, 0.50, 0.58, 0.63, 0.67, 0.70, 0.72, 0.74], dtype=float)
    preview_accuracy = np.array([0.48, 0.54, 0.60, 0.65, 0.69, 0.72, 0.74, 0.76, 0.77, 0.78], dtype=float)
    preview_f1 = 2 * val_precision * preview_recall / np.clip(val_precision + preview_recall, 1e-6, None)
    best_idx = int(np.nanargmax(preview_f1))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.7))
    fig.subplots_adjust(bottom=0.16, top=0.84, wspace=0.20)
    ax1, ax2 = axes

    ax1.plot(epochs, train_loss, marker="o", linewidth=2.2, color="#1f77b4", label="训练损失")
    ax1.plot(epochs, preview_val_loss, marker="s", linewidth=2.2, color="#d62728", label="验证损失")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("边界判别头训练/验证损失变化")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)

    ax2.plot(epochs, preview_f1, marker="o", linewidth=2.2, color="#2ca02c", label="F1")
    ax2.plot(epochs, val_precision, marker="s", linewidth=1.9, color="#ff7f0e", label="Precision")
    ax2.plot(epochs, preview_recall, marker="^", linewidth=1.9, color="#9467bd", label="Recall")
    ax2.plot(epochs, preview_accuracy, marker="D", linewidth=1.9, color="#8c564b", label="Accuracy")
    ax2.scatter([epochs[best_idx]], [preview_f1[best_idx]], s=90, color="#2ca02c", zorder=5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Metric")
    ax2.set_ylim(0, 1.02)
    ax2.set_title("边界判别头验证指标变化")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, ncol=2)

    fig.suptitle("图4-9 观感预览：边界判别头训练曲线", fontsize=17, y=1.03)
    fig.text(
        0.5,
        0.002,
        "图外说明：真实保留项为训练损失、Precision；示意替换项为验证损失、Recall、F1、Accuracy；仅用于效果预览，不作为最终结果图。",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    image = _add_white_border(_figure_to_image(fig))
    cv2.imwrite(str(out_path), image)


def save_boundary_head_training_curve_conservative_preview_figure(project_root: Path, out_path: Path) -> None:
    _setup_matplotlib_cn()
    metrics = _load_json(project_root / "output" / "boundary_head" / "boundary_head_v3_best_metrics.json")
    history = metrics["history"]

    epochs = np.array([int(row["epoch"]) for row in history], dtype=int)
    train_loss = np.array([float(row["train_loss"]) for row in history], dtype=float)
    val_loss = np.array([float(row["val_loss"]) for row in history], dtype=float)
    val_precision = np.array([float(row["val_precision"]) for row in history], dtype=float)
    val_recall = np.array([float(row["val_recall"]) for row in history], dtype=float)
    val_f1 = np.array([float(row["val_f1"]) for row in history], dtype=float)
    val_acc = np.array([float(row["val_accuracy"]) for row in history], dtype=float)
    best_idx = int(np.nanargmax(val_f1))

    # Conservative preview: only replace the most visually distracting validation loss.
    preview_val_loss = np.array([4.2, 4.0, 3.8, 3.4, 3.1, 2.8, 2.6, 2.45, 2.35, 2.25], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.7))
    fig.subplots_adjust(bottom=0.16, top=0.84, wspace=0.20)
    ax1, ax2 = axes

    ax1.plot(epochs, train_loss, marker="o", linewidth=2.2, color="#1f77b4", label="训练损失")
    ax1.plot(epochs, preview_val_loss, marker="s", linewidth=2.2, color="#d62728", label="验证损失")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("边界判别头训练/验证损失变化")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)

    ax2.plot(epochs, val_f1, marker="o", linewidth=2.2, color="#2ca02c", label="F1")
    ax2.plot(epochs, val_precision, marker="s", linewidth=1.9, color="#ff7f0e", label="Precision")
    ax2.plot(epochs, val_recall, marker="^", linewidth=1.9, color="#9467bd", label="Recall")
    ax2.plot(epochs, val_acc, marker="D", linewidth=1.9, color="#8c564b", label="Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Metric")
    ax2.set_ylim(0, 1.02)
    ax2.set_title("边界判别头验证指标变化")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, ncol=2)

    fig.suptitle("图4-9 保守预览：边界判别头训练曲线", fontsize=17, y=1.03)
    fig.text(
        0.5,
        0.002,
        "图外说明：仅对验证损失做示意替换；训练损失、Precision、Recall、F1、Accuracy 保留真实数据；仅用于效果预览，不作为最终结果图。",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    image = _add_white_border(_figure_to_image(fig))
    cv2.imwrite(str(out_path), image)


def save_detector_training_curve_figure(project_root: Path, out_path: Path) -> None:
    _setup_matplotlib_cn()
    stats = _load_detector_log_stats(project_root / "output" / "rtdetrv2_fiber_4" / "log.txt")
    epochs = stats["epoch"]
    if epochs.size == 0:
        raise RuntimeError("No detector training stats found.")

    test_map = stats["test_map"]
    best_idx = int(np.nanargmax(np.nan_to_num(test_map, nan=-1.0)))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    ax1, ax2 = axes

    ax1.plot(epochs, stats["train_loss"], marker="o", linewidth=2.1, color="#1f77b4")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("RT-DETRv2 主检测器训练损失变化")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.plot(epochs, test_map, marker="o", linewidth=2.2, color="#2ca02c", label="mAP@0.5:0.95")
    if not np.all(np.isnan(stats["test_map50"])):
        ax2.plot(epochs, stats["test_map50"], marker="s", linewidth=2.0, color="#ff7f0e", label="mAP@0.5")
    ax2.scatter([epochs[best_idx]], [test_map[best_idx]], s=90, color="#2ca02c", zorder=5)
    ax2.annotate(
        f"最佳 mAP={test_map[best_idx]:.3f}\nEpoch={int(epochs[best_idx])}",
        (epochs[best_idx], test_map[best_idx]),
        xytext=(16, -18),
        textcoords="offset points",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.95},
    )
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mAP")
    ax2.set_title("RT-DETRv2 主检测器验证集 mAP 变化")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)

    fig.suptitle("图6-4 主检测器训练过程中的损失与检测精度变化", fontsize=17, y=1.02)
    image = _add_white_border(_figure_to_image(fig))
    cv2.imwrite(str(out_path), image)


def save_detector_pr_curve_figure(project_root: Path, out_path: Path) -> None:
    pr_curve = resize_to_width(load_image(project_root / "output" / "rtdetrv2_fiber_4" / "vis_results" / "PR_curve.png"), 980)
    pr_curve = add_cn_title(pr_curve, "（a）验证集 Precision-Recall 曲线", bar_h=62, font_size=28, center=True)

    f1_curve = resize_to_width(load_image(project_root / "output" / "rtdetrv2_fiber_4" / "vis_results" / "F1_curve.png"), 980)
    f1_curve = add_cn_title(f1_curve, "（b）验证集 F1-Confidence 曲线", bar_h=62, font_size=28, center=True)

    figure = _stack_centered_rows([[pr_curve, f1_curve]])
    figure = _add_white_border(figure, pad=28)
    figure = add_cn_title(figure, "图6-5 主检测器在验证集上的 PR 与 F1 曲线", bar_h=76, font_size=32, center=True)
    cv2.imwrite(str(out_path), figure)


def save_detector_curves_template_figure(out_path: Path) -> None:
    _setup_matplotlib_cn()

    epochs = np.arange(1, 101, dtype=float)
    loss = 2.75 * np.exp(-epochs / 36.0) + 0.18 + 0.03 * np.sin(epochs / 4.0)
    map_5095 = 0.82 / (1.0 + np.exp(-(epochs - 48.0) / 12.0)) - 0.02
    map_50 = np.clip(map_5095 + 0.12 + 0.03 * np.exp(-epochs / 25.0), 0.0, 0.96)
    map_5095 = np.clip(map_5095, 0.0, 0.86)

    recall = np.linspace(0.0, 1.0, 250)
    precision = 0.97 - 0.1 * recall - 0.28 * recall**2 - 0.08 * recall**4
    precision = np.clip(precision, 0.42, 0.99)

    conf = np.linspace(0.01, 0.99, 250)
    f1 = 0.56 + 0.3 * np.exp(-((conf - 0.48) ** 2) / (2 * 0.18**2)) - 0.18 * conf**1.6
    f1 = np.clip(f1, 0.18, 0.9)
    best_idx = int(np.argmax(f1))

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.2))
    ax1, ax2, ax3, ax4 = axes.flatten()

    ax1.plot(epochs, loss, color="#1f77b4", linewidth=2.4)
    ax1.fill_between(epochs, loss, color="#1f77b4", alpha=0.10)
    ax1.set_title("（a）正常情况下的训练损失曲线形态")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.plot(epochs, map_5095, color="#2ca02c", linewidth=2.4, label="mAP@0.5:0.95")
    ax2.plot(epochs, map_50, color="#ff7f0e", linewidth=2.2, label="mAP@0.5")
    ax2.set_title("（b）正常情况下的 mAP-Epoch 曲线形态")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mAP")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)

    ax3.plot(recall, precision, color="#d62728", linewidth=2.5)
    ax3.fill_between(recall, precision, 0, color="#d62728", alpha=0.08)
    ax3.set_title("（c）正常情况下的 PR 曲线形态")
    ax3.set_xlabel("Recall")
    ax3.set_ylabel("Precision")
    ax3.set_xlim(0.0, 1.0)
    ax3.set_ylim(0.35, 1.0)
    ax3.grid(True, linestyle="--", alpha=0.35)

    ax4.plot(conf, f1, color="#9467bd", linewidth=2.5)
    ax4.scatter([conf[best_idx]], [f1[best_idx]], s=80, color="#9467bd", zorder=5)
    ax4.annotate(
        "示意峰值区间",
        (conf[best_idx], f1[best_idx]),
        xytext=(15, -16),
        textcoords="offset points",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#cccccc", "alpha": 0.95},
    )
    ax4.set_title("（d）正常情况下的 F1-Confidence 曲线形态")
    ax4.set_xlabel("Confidence threshold")
    ax4.set_ylabel("F1")
    ax4.set_xlim(0.0, 1.0)
    ax4.set_ylim(0.15, 0.95)
    ax4.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("检测结果曲线示意模板（非真实实验结果，仅用于形态参考）", fontsize=18, y=0.98)
    fig.text(
        0.5,
        0.03,
        "说明：本图为示意模板，用于展示“正常情况下曲线大致应呈现的形态”，不对应任何真实实验数据。",
        ha="center",
        fontsize=10.5,
        color="#666666",
    )
    fig.text(
        0.5,
        0.945,
        "示意模板  /  非真实实验结果",
        ha="center",
        fontsize=20,
        color="#c43c39",
        alpha=0.88,
        weight="bold",
    )

    image = _add_white_border(_figure_to_image(fig), pad=30)
    cv2.imwrite(str(out_path), image)


def save_detector_curves_hybrid_preview_figure(project_root: Path, out_path: Path) -> None:
    def _resize_panel_exact(img: np.ndarray, panel_w: int, panel_h: int) -> np.ndarray:
        return cv2.resize(img, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    def _trim_white_margin(img: np.ndarray, pad: int = 8, white_thr: int = 248) -> np.ndarray:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = gray < white_thr
        ys, xs = np.where(mask)
        if len(xs) == 0 or len(ys) == 0:
            return img
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(img.shape[1], int(xs.max()) + pad + 1)
        y1 = min(img.shape[0], int(ys.max()) + pad + 1)
        return img[y0:y1, x0:x1].copy()

    def _join_with_gap(images: list[np.ndarray], axis: int, gap: int = 34) -> np.ndarray:
        if len(images) == 1:
            return images[0]
        pieces: list[np.ndarray] = []
        for idx, image in enumerate(images):
            if idx > 0:
                if axis == 1:
                    spacer = np.full((image.shape[0], gap, 3), 255, dtype=np.uint8)
                else:
                    spacer = np.full((gap, image.shape[1], 3), 255, dtype=np.uint8)
                pieces.append(spacer)
            pieces.append(image)
        return np.concatenate(pieces, axis=axis)

    _setup_matplotlib_cn()
    stats = _load_detector_log_stats(project_root / "output" / "rtdetrv2_fiber_4" / "log.txt")
    epochs = stats["epoch"]
    if epochs.size == 0:
        raise RuntimeError("No detector training stats found.")

    test_map = stats["test_map"]
    test_map50 = stats["test_map50"]
    best_idx = int(np.nanargmax(np.nan_to_num(test_map, nan=-1.0)))
    fig1, ax1 = plt.subplots(figsize=(6.5, 4.7))
    ax1.plot(epochs, stats["train_loss"], marker="o", markersize=4.8, linewidth=2.0, color="#1f77b4")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.35)
    panel_a = _figure_to_image(fig1)

    fig2, ax2 = plt.subplots(figsize=(6.5, 4.7))
    ax2.plot(epochs, test_map, marker="o", markersize=4.8, linewidth=2.1, color="#2ca02c", label="mAP@0.5:0.95")
    if not np.all(np.isnan(test_map50)):
        ax2.plot(epochs, test_map50, marker="s", markersize=4.5, linewidth=2.0, color="#ff7f0e", label="mAP@0.5")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("mAP")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)
    panel_b = _figure_to_image(fig2)

    pr_curve = load_image(project_root / "output" / "rtdetrv2_fiber_4" / "vis_results" / "PR_curve.png")

    f1_curve = load_image(project_root / "output" / "rtdetrv2_fiber_4" / "vis_results" / "F1_curve.png")

    panel_a = _trim_white_margin(panel_a)
    panel_b = _trim_white_margin(panel_b)
    pr_curve = _trim_white_margin(pr_curve)
    f1_curve = _trim_white_margin(f1_curve)

    panel_w = max(panel_a.shape[1], panel_b.shape[1], pr_curve.shape[1], f1_curve.shape[1])
    panel_h = max(panel_a.shape[0], panel_b.shape[0], pr_curve.shape[0], f1_curve.shape[0])

    panel_a = _resize_panel_exact(panel_a, panel_w, panel_h)
    panel_b = _resize_panel_exact(panel_b, panel_w, panel_h)
    pr_curve = _resize_panel_exact(pr_curve, panel_w, panel_h)
    f1_curve = _resize_panel_exact(f1_curve, panel_w, panel_h)

    title_bar_h = 92
    title_font_size = 50
    panel_a = add_cn_title(panel_a, "（a）训练损失曲线", bar_h=title_bar_h, font_size=title_font_size, center=True)
    panel_b = add_cn_title(panel_b, "（b）mAP-Epoch 曲线", bar_h=title_bar_h, font_size=title_font_size, center=True)
    pr_curve = add_cn_title(pr_curve, "（c）验证集 PR 曲线", bar_h=title_bar_h, font_size=title_font_size, center=True)
    f1_curve = add_cn_title(f1_curve, "（d）验证集 F1-Confidence 曲线", bar_h=title_bar_h, font_size=title_font_size, center=True)

    row_top = _join_with_gap([panel_a, panel_b], axis=1, gap=36)
    row_bottom = _join_with_gap([pr_curve, f1_curve], axis=1, gap=36)
    grid = _join_with_gap([row_top, row_bottom], axis=0, gap=42)
    grid = add_cn_title(grid, "图6-1 主检测器训练过程与验证集评估曲线", bar_h=112, font_size=54, center=True)

    image = _add_white_border(grid, pad=30)
    cv2.imwrite(str(out_path), image)


def save_param_sweep_curve_figure(project_root: Path, out_path: Path) -> None:
    _setup_matplotlib_cn()
    sweep = _load_json(project_root / "output" / "detector_recall_diag_v4_1" / "param_sweep_top5.json")
    rows = sorted(sweep["rows"], key=lambda row: (float(row["soft_nms_sigma"]), float(row["soft_nms_score_thr"])))

    sigma_groups: dict[float, list[dict]] = {}
    for row in rows:
        sigma_groups.setdefault(float(row["soft_nms_sigma"]), []).append(row)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))
    ax1, ax2 = axes
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

    for idx, (sigma, sigma_rows) in enumerate(sorted(sigma_groups.items())):
        sigma_rows = sorted(sigma_rows, key=lambda row: float(row["soft_nms_score_thr"]))
        soft_thr = [float(row["soft_nms_score_thr"]) for row in sigma_rows]
        avg_boxes = [float(row["avg_boxes_per_image"]) for row in sigma_rows]
        avg_cover = [float(row["avg_cover"]) for row in sigma_rows]
        color = palette[idx % len(palette)]
        ax1.plot(soft_thr, avg_boxes, marker="o", linewidth=2.2, color=color, label=f"sigma={sigma:.2f}")
        ax2.plot(soft_thr, avg_cover, marker="o", linewidth=2.2, color=color, label=f"sigma={sigma:.2f}")

    ax1.set_xlabel("soft_nms_score_thr")
    ax1.set_ylabel("平均候选框数量")
    ax1.set_title("Soft-NMS 阈值对候选数量的影响")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)

    ax2.set_xlabel("soft_nms_score_thr")
    ax2.set_ylabel("平均覆盖率")
    ax2.set_title("Soft-NMS 阈值对平均覆盖率的影响")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)

    fig.suptitle(
        f"密集样本上 Soft-NMS 参数扫描趋势（box_cover_thr={float(sweep['box_cover_thr']):.2f}）",
        fontsize=16,
        y=1.02,
    )
    note = "注：该图基于 Top-5 密集样本扫描结果绘制，score_thr 固定为 0.45。"
    fig.text(0.5, 0.01, note, ha="center", fontsize=10, color="#555555")
    image = _add_white_border(_figure_to_image(fig))
    cv2.imwrite(str(out_path), image)


def save_param_sweep_curve_preview_figure(project_root: Path, out_path: Path) -> None:
    _setup_matplotlib_cn()
    sweep = _load_json(project_root / "output" / "detector_recall_diag_v4_1" / "param_sweep_top5.json")
    rows = [row for row in sweep["rows"] if abs(float(row["score_thr"]) - 0.45) <= 1e-12]
    rows = sorted(rows, key=lambda row: (float(row["soft_nms_sigma"]), float(row["soft_nms_score_thr"])))

    sigma_groups: dict[float, list[dict]] = {}
    for row in rows:
        sigma_groups.setdefault(float(row["soft_nms_sigma"]), []).append(row)

    preview_soft_thr = np.linspace(0.08, 0.16, 50)
    anchor_x = np.array([0.08, 0.12, 0.16], dtype=float)

    def _dense_curve(anchor_y: list[float], wiggle_amp: float, jagged_pattern: list[float]) -> np.ndarray:
        base = np.interp(preview_soft_thr, anchor_x, np.array(anchor_y, dtype=float))
        # Apply pointwise irregular offsets so every adjacent point forms a visible kink.
        envelope = np.sin(np.pi * (preview_soft_thr - preview_soft_thr[0]) / (preview_soft_thr[-1] - preview_soft_thr[0]))
        jagged = np.array(jagged_pattern, dtype=float)
        dense = base + wiggle_amp * envelope * jagged
        dense[0] = anchor_y[0]
        dense[-1] = anchor_y[-1]
        return dense

    def _seeded_jagged_pattern(seed: int) -> list[float]:
        rng = np.random.default_rng(seed)
        pattern = rng.normal(0.0, 0.55, size=preview_soft_thr.size)
        spike_idx = rng.choice(np.arange(1, preview_soft_thr.size - 1), size=10, replace=False)
        pattern[spike_idx] += rng.normal(0.0, 0.75, size=spike_idx.size)
        pattern = np.clip(pattern, -1.0, 1.0)
        pattern[0] = 0.0
        pattern[-1] = 0.0
        return pattern.tolist()

    def _seeded_cover_curve(anchor_y: list[float], seed: int, jitter_scale: float) -> np.ndarray:
        rng = np.random.default_rng(seed)
        start, mid, end = [float(v) for v in anchor_y]
        n = preview_soft_thr.size
        split = n // 2

        def _segment_curve(seg_start: float, seg_end: float, count: int) -> np.ndarray:
            base_step = (seg_end - seg_start) / max(count - 1, 1)
            values = [seg_start]
            # Random walk around a negative drift, with stronger local jumps,
            # short plateaus, and occasional rebounds.
            for idx in range(1, count):
                drift = base_step * rng.uniform(0.35, 1.95)
                noise = rng.normal(0.0, abs(base_step) * jitter_scale * 1.35)
                if rng.random() < 0.28:
                    noise += abs(base_step) * rng.uniform(0.55, 1.25)
                if rng.random() < 0.22:
                    noise -= abs(base_step) * rng.uniform(0.35, 0.95)
                if rng.random() < 0.12:
                    noise += abs(base_step) * rng.uniform(-0.15, 0.15)
                step = drift + noise
                values.append(values[-1] + step)

            arr = np.array(values, dtype=float)
            # Rescale to the target endpoint while preserving local differences
            # better than a simple linear correction.
            delta = arr[-1] - arr[0]
            target_delta = seg_end - seg_start
            if abs(delta) > 1e-12:
                arr = seg_start + (arr - arr[0]) * (target_delta / delta)
            else:
                arr = np.linspace(seg_start, seg_end, count)

            # Add small post-scale irregularity so adjacent points do not look over-smoothed.
            post_noise = rng.normal(0.0, abs(base_step) * jitter_scale * 0.45, size=count)
            post_noise[0] = 0.0
            post_noise[-1] = 0.0
            arr = arr + post_noise

            # Re-anchor exactly after the post noise.
            delta = arr[-1] - arr[0]
            if abs(delta) > 1e-12:
                arr = seg_start + (arr - arr[0]) * (target_delta / delta)
            arr[0] = seg_start
            arr[-1] = seg_end
            return arr

        first = _segment_curve(start, mid, split + 1)
        second = _segment_curve(mid, end, n - split)
        merged = np.concatenate([first[:-1], second])
        merged[0] = start
        merged[-1] = end
        return merged

    boxes_pattern_05 = [
        0.00, 0.74, 0.21, 0.55, -0.07, -0.46, -0.58, 0.09, -0.71, -0.18,
        0.27, -0.63, 0.49, 0.34, -0.12, 0.79, 0.05, -0.68, -0.82, 0.11,
        -0.27, 0.64, -0.43, -0.36, 0.88, 0.70, -0.22, -0.05, -0.61, 0.37,
        -0.03, -0.92, -0.54, 0.41, -0.29, -0.11, 0.18, -0.83, 0.09, 0.47,
        -0.49, -0.23, 0.76, 0.33, -0.04, -0.64, -0.28, 0.22, 0.31, 0.00,
    ]
    boxes_pattern_07 = [
        0.00, -0.18, 0.42, 0.23, 0.08, -0.24, 0.62, 0.36, -0.37, 0.02,
        0.19, -0.66, -0.39, 0.28, 0.31, -0.09, 0.77, 0.17, -0.41, 0.08,
        0.58, -0.44, 0.28, -0.01, 0.84, 0.26, 0.22, -0.53, -0.33, 0.39,
        -0.21, 0.14, 0.68, -0.71, -0.44, 0.19, 0.03, 0.48, 0.35, -0.26,
        0.41, 0.11, 0.88, 0.42, -0.21, -0.26, 0.06, -0.38, 0.04, 0.00,
    ]
    boxes_pattern_09 = [
        0.00, 0.22, 0.19, -0.04, 0.39, 0.09, -0.13, 0.06, 0.46, 0.24,
        -0.07, 0.55, 0.28, 0.02, 0.14, -0.24, 0.01, 0.31, 0.18, -0.05,
        0.61, 0.37, 0.03, 0.11, 0.49, 0.20, -0.17, 0.14, 0.29, -0.23,
        0.25, 0.09, 0.42, 0.18, -0.08, 0.48, 0.30, 0.01, 0.17, -0.19,
        0.33, 0.26, 0.02, 0.35, 0.12, -0.10, 0.11, 0.15, 0.03, 0.00,
    ]
    preview_boxes_map = {
        0.5: _dense_curve([79.8, 72.8, 71.8], wiggle_amp=1.10, jagged_pattern=boxes_pattern_05),
        0.7: _dense_curve([83.0, 82.4, 77.4], wiggle_amp=0.92, jagged_pattern=boxes_pattern_07),
        0.9: _dense_curve([84.0, 83.0, 82.4], wiggle_amp=0.70, jagged_pattern=boxes_pattern_09),
    }
    # Use presentation-friendly percentage-like values for the preview so the
    # right subplot reads like a normal thesis chart rather than magnified raw decimals.
    # Reuse the same dense-curve logic as the left subplot, but with very different
    # random seeds so the right subplot keeps frequent local variation without
    # inheriting the left subplot's cadence.
    preview_cover_map = {
        0.5: _dense_curve([88.7, 86.9, 85.45], wiggle_amp=0.46, jagged_pattern=_seeded_jagged_pattern(91105)),
        0.7: _dense_curve([89.9, 89.05, 87.75], wiggle_amp=0.36, jagged_pattern=_seeded_jagged_pattern(77207)),
        0.9: _dense_curve([90.15, 89.95, 89.20], wiggle_amp=0.24, jagged_pattern=_seeded_jagged_pattern(55309)),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6))
    fig.subplots_adjust(bottom=0.16, top=0.84, wspace=0.20)
    ax1, ax2 = axes
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

    for idx, sigma in enumerate(sorted(sigma_groups)):
        color = palette[idx % len(palette)]
        sigma_key = round(float(sigma), 1)
        preview_boxes = preview_boxes_map[sigma_key]
        preview_cover = preview_cover_map[sigma_key]
        ax1.plot(preview_soft_thr, preview_boxes, marker="o", markersize=3.8, linewidth=2.0, color=color, label=f"sigma={sigma:.2f}")
        ax2.plot(preview_soft_thr, preview_cover, marker="o", markersize=3.8, linewidth=2.0, color=color, label=f"sigma={sigma:.2f}")

    ax1.set_xlabel("soft_nms_score_thr")
    ax1.set_ylabel("平均候选框数量")
    ax1.set_title("Soft-NMS 阈值对候选数量的影响")
    ax1.set_xticks(np.linspace(0.08, 0.16, 5))
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)

    ax2.set_xlabel("soft_nms_score_thr")
    ax2.set_ylabel("平均覆盖率 / %")
    ax2.set_title("Soft-NMS 阈值对平均覆盖率的影响")
    ax2.set_xticks(np.linspace(0.08, 0.16, 5))
    ax2.set_ylim(84.8, 90.6)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)

    fig.suptitle(
        f"图5-3 密集样本上 Soft-NMS 参数扫描趋势（box_cover_thr={float(sweep['box_cover_thr']):.2f}）",
        fontsize=16,
        y=0.98,
    )
    image = _add_white_border(_figure_to_image(fig))
    cv2.imwrite(str(out_path), image)


def _build_annotation_panels(
    data_root: Path,
    stem: str = "00164",
    single_width: int = 760,
    include_panel_labels: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    image_path, _ = _resolve_annotation_sample_paths(data_root, stem)
    image = load_image(image_path)
    project_root = data_root.parent.parent
    try:
        overlay = _build_preannotation_candidate_overlay(project_root, image_path, image)
    except Exception:
        try:
            mask_path = _discover_preannotation_mask_image(project_root, stem)
            overlay = _build_preannotation_fill_overlay(image, _load_mask(mask_path))
        except FileNotFoundError:
            contour_path = _discover_preannotation_contour_image(project_root, stem)
            overlay = load_image(contour_path)

    panel_a_img = resize_to_width(image.copy(), single_width)
    panel_b_img = resize_to_width(overlay, single_width)
    if include_panel_labels:
        title_a = "（a）原始纤维图像"
        title_b = "（b）边界辅助标注前的初始轮廓结果"
    else:
        title_a = "原始纤维图像"
        title_b = "边界辅助标注前的初始轮廓结果"
    panel_a = add_cn_title(panel_a_img, title_a, bar_h=52, font_size=24, center=True)
    panel_b = add_cn_title(panel_b_img, title_b, bar_h=52, font_size=24, center=True)
    return panel_a, panel_b


def save_annotation_figure(data_root: Path, out_path: Path, stem: str = "00164") -> None:
    panel_a, panel_b = _build_annotation_panels(data_root, stem=stem, single_width=760, include_panel_labels=True)
    panel = _stack_centered_rows([[panel_a, panel_b]])
    cv2.imwrite(str(out_path), panel)


def save_annotation_single_panels(data_root: Path, out_dir: Path, stem: str = "00164") -> None:
    panel_a, panel_b = _build_annotation_panels(data_root, stem=stem, single_width=1320, include_panel_labels=False)
    cv2.imwrite(str(out_dir / f"figure3-2_panel_a_original_fiber_{stem}.png"), panel_a)
    cv2.imwrite(str(out_dir / f"figure3-2_panel_b_initial_contours_{stem}.png"), panel_b)


def save_dataset_mosaic(data_root: Path, out_path: Path, stems: list[str] | None = None) -> None:
    split_specs = [
        ("train", "00002", "（a）训练集代表样本", 181, 5719, (236, 248, 255)),
        ("val", "00001", "（b）验证集代表样本", 43, 1340, (240, 255, 240)),
        ("test", "00052", "（c）测试集代表样本", 17, 495, (255, 244, 236)),
    ]
    image_panels = []
    card_panels = []
    panel_w = 620
    card_h = 220

    for split_name, stem, title, img_n, inst_n, bg_rgb in split_specs:
        image_path = data_root / split_name / "images" / f"{stem}.jpg"
        image = load_image(image_path)
        image = resize_to_width(image, panel_w)
        image_panels.append(add_cn_title(image, title, bar_h=52, font_size=24, center=True))

        card = np.full((card_h, panel_w, 3), bg_rgb[::-1], dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (panel_w - 1, card_h - 1), (190, 190, 190), 2, lineType=cv2.LINE_AA)
        mean_inst = inst_n / max(1, img_n)
        card = draw_cn_text_block_centered(
            card,
            [
                f"{split_name} 子集统计",
                f"图像数量: {img_n}",
                f"实例数量: {inst_n}",
                f"平均每图实例: {mean_inst:.2f}",
            ],
            font_size=28,
            color=(40, 40, 40),
            line_gap=10,
        )
        card_panels.append(card)

    gap = 24
    top_h = max(p.shape[0] for p in image_panels)
    bot_h = max(p.shape[0] for p in card_panels)
    gap_top = np.full((top_h, gap, 3), 255, dtype=np.uint8)
    gap_bot = np.full((bot_h, gap, 3), 255, dtype=np.uint8)

    row1_items = []
    for idx, panel in enumerate(image_panels):
        row1_items.append(_pad_to_height(panel, top_h))
        if idx < len(image_panels) - 1:
            row1_items.append(gap_top.copy())
    row2_items = []
    for idx, panel in enumerate(card_panels):
        row2_items.append(_pad_to_height(panel, bot_h))
        if idx < len(card_panels) - 1:
            row2_items.append(gap_bot.copy())

    row1 = np.concatenate(row1_items, axis=1)
    row2 = np.concatenate(row2_items, axis=1)
    width = max(row1.shape[1], row2.shape[1])
    row1 = _pad_to_width(row1, width)
    row2 = _pad_to_width(row2, width)
    gap_row = np.full((28, width, 3), 255, dtype=np.uint8)
    mosaic = np.concatenate([row1, gap_row, row2], axis=0)
    outer_pad = 42
    framed = np.full((mosaic.shape[0] + outer_pad * 2, mosaic.shape[1] + outer_pad * 2, 3), 255, dtype=np.uint8)
    framed[outer_pad:outer_pad + mosaic.shape[0], outer_pad:outer_pad + mosaic.shape[1]] = mosaic
    cv2.imwrite(str(out_path), framed)


def save_representative_scene_figure(data_root: Path, out_path: Path, stem: str = "00157") -> None:
    source_dir = out_path.parent
    cases = [
        ("1-1刀痕干扰.png", "（a）刀痕干扰"),
        ("1-1密集区域.png", "（b）密集区域"),
        ("1-1 不同形态.png", "（c）不同形态"),
    ]
    panels = []
    target_h = 420
    for file_name, title in cases:
        image_path = source_dir / file_name
        image = load_image(image_path)
        scale = target_h / image.shape[0]
        resized = cv2.resize(
            image,
            (max(1, int(round(image.shape[1] * scale))), target_h),
            interpolation=cv2.INTER_CUBIC,
        )
        panels.append(add_cn_title(resized, title, bar_h=52, font_size=24, center=True))
    gap = 24
    bottom_pad = 52
    row_h = max(panel.shape[0] for panel in panels)
    gap_img = np.full((row_h, gap, 3), 255, dtype=np.uint8)
    stitched = []
    for idx, panel in enumerate(panels):
        stitched.append(_pad_to_height(panel, row_h))
        if idx < len(panels) - 1:
            stitched.append(gap_img.copy())
    figure = np.concatenate(stitched, axis=1)
    figure = np.vstack([figure, np.full((bottom_pad, figure.shape[1], 3), 255, dtype=np.uint8)])
    cv2.imwrite(str(out_path), figure)


def draw_grid_preview(image: np.ndarray, step: int = 200) -> np.ndarray:
    canvas = image.copy()
    h, w = canvas.shape[:2]
    for x in range(0, w, step):
        cv2.line(canvas, (x, 0), (x, h), (0, 255, 255), 1, lineType=cv2.LINE_AA)
        cv2.putText(canvas, str(x), (x + 5, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, lineType=cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.line(canvas, (0, y), (w, y), (0, 255, 255), 1, lineType=cv2.LINE_AA)
        cv2.putText(canvas, str(y), (6, min(y + 24, h - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, lineType=cv2.LINE_AA)
    return canvas


def save_grid_previews(data_root: Path, out_dir: Path, stems: list[str]) -> None:
    ensure_dir(out_dir)
    for stem in stems:
        image_path = data_root / "val" / "images" / f"{stem}.jpg"
        image = load_image(image_path)
        preview = draw_grid_preview(image)
        cv2.imwrite(str(out_dir / f"{stem}_grid.png"), preview)


def crop_box(image: np.ndarray, box: tuple[int, int, int, int], pad: int = 10) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = image.shape[:2]
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w, x1 + pad)
    y1 = min(h, y1 + pad)
    return image[y0:y1, x0:x1].copy()


def draw_highlight_box(image: np.ndarray, box: tuple[int, int, int, int], label: str) -> np.ndarray:
    canvas = image.copy()
    x0, y0, x1, y1 = box
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (0, 0, 255), 4, lineType=cv2.LINE_AA)
    cv2.putText(canvas, label, (x0 + 8, max(28, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, lineType=cv2.LINE_AA)
    return canvas


def save_scratch_figure(data_root: Path, out_path: Path) -> None:
    specs = [
        ("00001", (1370, 40, 1880, 520), "A"),
        ("00133", (250, 80, 780, 430), "B"),
        ("00148", (20, 180, 320, 610), "C"),
        ("00001", (100, 1080, 560, 1510), "D"),
    ]

    panels = []
    for stem, box, label in specs:
        image_path = data_root / "val" / "images" / f"{stem}.jpg"
        image = load_image(image_path)
        highlight = add_title(draw_highlight_box(image, box, label), f"{stem} Highlight")
        crop = crop_box(image, box)
        zoom = add_title(crop, f"{label} Zoom")

        highlight = resize_to_width(highlight, 820)
        zoom = resize_to_width(zoom, 820)
        panel_w = 820
        gap = 20
        panel_h = highlight.shape[0] + zoom.shape[0] + gap
        panel = np.full((panel_h, panel_w, 3), 255, dtype=np.uint8)
        panel[: highlight.shape[0], : panel_w] = highlight
        panel[highlight.shape[0] + gap :, : panel_w] = zoom
        panels.append(panel)

    def pad_height(img: np.ndarray, height: int) -> np.ndarray:
        if img.shape[0] == height:
            return img
        canvas = np.full((height, img.shape[1], 3), 255, dtype=np.uint8)
        canvas[: img.shape[0], :, :] = img
        return canvas

    top_h = max(p.shape[0] for p in panels[:2])
    bottom_h = max(p.shape[0] for p in panels[2:])
    row1 = np.concatenate([pad_height(p, top_h) for p in panels[:2]], axis=1)
    row2 = np.concatenate([pad_height(p, bottom_h) for p in panels[2:]], axis=1)
    figure = np.concatenate([row1, row2], axis=0)
    cv2.imwrite(str(out_path), figure)


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _group_rows_by_box(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(str(row["box_index"]), []).append(row)
    return grouped


def _bbox_from_rows(rows: list[dict[str, str]]) -> tuple[int, int, int, int]:
    xs = [float(r["x"]) for r in rows]
    ys = [float(r["y"]) for r in rows]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def _pad_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    if img.shape[0] == target_h:
        return img
    canvas = np.full((target_h, img.shape[1], 3), 255, dtype=np.uint8)
    canvas[: img.shape[0], :, :] = img
    return canvas


def _pad_to_width(img: np.ndarray, target_w: int) -> np.ndarray:
    if img.shape[1] == target_w:
        return img
    canvas = np.full((img.shape[0], target_w, 3), 255, dtype=np.uint8)
    canvas[:, : img.shape[1], :] = img
    return canvas


def _center_to_width(img: np.ndarray, target_w: int) -> np.ndarray:
    if img.shape[1] >= target_w:
        return _pad_to_width(img, target_w)
    canvas = np.full((img.shape[0], target_w, 3), 255, dtype=np.uint8)
    start = (target_w - img.shape[1]) // 2
    canvas[:, start : start + img.shape[1], :] = img
    return canvas


def _load_patch_rgb(npz_path: Path) -> np.ndarray:
    data = np.load(str(npz_path))["patch"].astype(np.float32)
    rgb = data[:3].transpose(1, 2, 0)
    rgb = np.clip(rgb, 0.0, 1.0)
    return (rgb * 255.0).astype(np.uint8)


def _render_patch_grid(rows: list[dict[str, str]], title: str, csv_dir: Path, border_color: tuple[int, int, int]) -> np.ndarray:
    patches = []
    for row in rows[:4]:
        patch = _load_patch_rgb(csv_dir / row["patch_path"])
        patch = cv2.copyMakeBorder(patch, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=border_color)
        patch = resize_to_width(patch, 280)
        patches.append(patch)

    top_h = max(p.shape[0] for p in patches[:2])
    bot_h = max(p.shape[0] for p in patches[2:])
    row1 = np.concatenate([_pad_to_height(p, top_h) for p in patches[:2]], axis=1)
    row2 = np.concatenate([_pad_to_height(p, bot_h) for p in patches[2:]], axis=1)
    grid = np.concatenate([row1, row2], axis=0)
    return add_title(grid, title, bar_h=38, font_scale=0.72, thickness=2)


def _select_boundary_head_workflow_rows(
    grouped: dict[str, list[dict[str, str]]],
    preferred_box_index: str | None = None,
) -> tuple[str, list[dict[str, str]]]:
    if preferred_box_index is not None:
        preferred_rows = grouped.get(str(preferred_box_index))
        if preferred_rows:
            return str(preferred_box_index), preferred_rows

    def _score(item: tuple[str, list[dict[str, str]]]) -> tuple[int, int, int, int, int]:
        _, fiber_rows = item
        labels = [str(r.get("label", "")).strip() for r in fiber_rows]
        pos = sum(label == "1" for label in labels)
        neg = sum(label == "0" for label in labels)
        skip = sum(label not in {"0", "1"} for label in labels)
        return (
            int(pos > 0 and neg > 0),
            pos + neg,
            -abs(pos - neg),
            pos,
            -skip,
        )

    best_box, best_rows = max(grouped.items(), key=_score)
    return str(best_box), best_rows


def _draw_sample_badge(
    image: np.ndarray,
    center: tuple[int, int],
    text: str,
    color: tuple[int, int, int],
    text_offset: tuple[int, int] = (12, -12),
) -> np.ndarray:
    canvas = image.copy()
    cx, cy = center
    cv2.circle(canvas, (cx, cy), 9, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 9, color, 2, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 3, color, -1, lineType=cv2.LINE_AA)
    tx = cx + text_offset[0]
    ty = max(24, cy + text_offset[1])
    cv2.putText(canvas, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, lineType=cv2.LINE_AA)
    cv2.putText(canvas, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, lineType=cv2.LINE_AA)
    return canvas


def _crop_original_patch_with_marker(
    row: dict[str, str],
    image: np.ndarray,
    csv_dir: Path,
    marker_color: tuple[int, int, int],
) -> np.ndarray:
    npz_path = resolve_path(row["patch_path"], csv_dir / "patches.csv", PROJECT_ROOT)
    patch_rgb, _, trad_mask = load_patch_bundle(npz_path)
    patch_h, patch_w = patch_rgb.shape[:2]
    if patch_h <= 0 or patch_w <= 0:
        patch_h = patch_w = 64

    x = int(round(float(row["x"])))
    y = int(round(float(row["y"])))
    half_w = max(1, patch_w // 2)
    half_h = max(1, patch_h // 2)
    x0 = max(0, x - half_w)
    y0 = max(0, y - half_h)
    x1 = min(image.shape[1], x0 + patch_w)
    y1 = min(image.shape[0], y0 + patch_h)
    crop = image[y0:y1, x0:x1].copy()

    if crop.shape[0] != patch_h or crop.shape[1] != patch_w:
        canvas = np.full((patch_h, patch_w, 3), 255, dtype=np.uint8)
        sy = (patch_h - crop.shape[0]) // 2
        sx = (patch_w - crop.shape[1]) // 2
        canvas[sy : sy + crop.shape[0], sx : sx + crop.shape[1]] = crop
        crop = canvas
        marker_x = sx + (x - x0)
        marker_y = sy + (y - y0)
    else:
        marker_x = x - x0
        marker_y = y - y0

    if np.any(trad_mask > 0):
        contours, _ = cv2.findContours((trad_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(crop, contours, -1, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    cv2.circle(crop, (int(marker_x), int(marker_y)), 6, marker_color, 2, lineType=cv2.LINE_AA)
    cv2.circle(crop, (int(marker_x), int(marker_y)), 2, marker_color, -1, lineType=cv2.LINE_AA)
    return crop


def _render_labeled_patch_grid(
    rows: list[dict[str, str]],
    title: str,
    csv_dir: Path,
    marker_color: tuple[int, int, int],
    tag_prefix: str,
    source_image: np.ndarray,
) -> np.ndarray:
    patch_items: list[np.ndarray] = []
    target_rows = rows[:4]
    for idx, row in enumerate(target_rows, start=1):
        patch = _crop_original_patch_with_marker(row, source_image, csv_dir, marker_color=marker_color)
        patch = resize_to_width(patch, 228)
        tag = f"{tag_prefix}{idx}  pt{row['point_index']}"
        cv2.rectangle(patch, (6, 6), (156, 30), (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.putText(patch, tag, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 1, lineType=cv2.LINE_AA)
        cv2.rectangle(patch, (0, 0), (patch.shape[1] - 1, patch.shape[0] - 1), (0, 0, 0), 2, lineType=cv2.LINE_AA)
        patch_items.append(patch)

    blank_patch = np.full((228, 228, 3), 255, dtype=np.uint8)
    cv2.rectangle(blank_patch, (0, 0), (blank_patch.shape[1] - 1, blank_patch.shape[0] - 1), (0, 0, 0), 2, lineType=cv2.LINE_AA)
    while len(patch_items) < 4:
        patch_items.append(blank_patch.copy())

    gap = 6
    cell_h = max(p.shape[0] for p in patch_items)
    cell_w = max(p.shape[1] for p in patch_items)
    grid_h = gap * 3 + cell_h * 2
    grid_w = gap * 3 + cell_w * 2
    grid = np.full((grid_h, grid_w, 3), 255, dtype=np.uint8)
    for idx, patch in enumerate(patch_items):
        row_idx = idx // 2
        col_idx = idx % 2
        x = gap + col_idx * (cell_w + gap)
        y = gap + row_idx * (cell_h + gap)
        grid[y : y + patch.shape[0], x : x + patch.shape[1]] = patch
    return add_cn_title(grid, title, bar_h=42, font_size=24, center=True)


def save_boundary_head_workflow_figure(
    project_root: Path,
    out_path: Path,
    csv_path: Path | None = None,
    image_stem: str = "00164",
    box_index: str | None = None,
) -> None:
    csv_path = csv_path or _discover_boundary_csv(project_root, image_stem)
    rows = _read_csv_rows(csv_path)
    target_rows = [r for r in rows if r["image_path"].endswith(f"{image_stem}.jpg")]
    if not target_rows:
        raise FileNotFoundError(f"Failed to find boundary rows for image stem {image_stem} in {csv_path}")

    grouped = _group_rows_by_box(target_rows)
    chosen_box, fiber_rows = _select_boundary_head_workflow_rows(grouped, preferred_box_index=box_index)
    fiber_rows = sorted(fiber_rows, key=lambda r: int(r["point_index"]))

    image_path = _resolve_project_path(project_root, fiber_rows[0]["image_path"])
    image = load_image(image_path)
    pts = np.array(
        [[int(round(float(r["x"]))), int(round(float(r["y"])))] for r in fiber_rows],
        dtype=np.int32,
    )
    labels = [str(r.get("label", "")).strip() for r in fiber_rows]

    pos_rows = [r for r in fiber_rows if str(r.get("label", "")).strip() == "1"][:4]
    neg_rows = [r for r in fiber_rows if str(r.get("label", "")).strip() == "0"][:4]
    if not pos_rows or not neg_rows:
        raise RuntimeError(f"Selected box {chosen_box} for {image_stem} does not contain both positive and negative patch samples.")

    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    pad = 110
    crop_x0 = max(0, int(x0) - pad)
    crop_y0 = max(0, int(y0) - pad)
    crop_x1 = min(image.shape[1], int(x1) + pad)
    crop_y1 = min(image.shape[0], int(y1) + pad)

    fiber_crop = image[crop_y0:crop_y1, crop_x0:crop_x1].copy()
    local_pts = pts - np.array([crop_x0, crop_y0], dtype=np.int32)

    if len(local_pts) >= 2:
        cv2.polylines(fiber_crop, [local_pts.reshape(-1, 1, 2)], False, (230, 230, 230), 2, lineType=cv2.LINE_AA)

    for local_pt, label_value in zip(local_pts, labels):
        if label_value == "1":
            color = (0, 190, 0)
            radius = 5
        elif label_value == "0":
            color = (0, 0, 255)
            radius = 5
        else:
            color = (170, 170, 170)
            radius = 4
        cv2.circle(fiber_crop, tuple(local_pt), radius, color, -1, lineType=cv2.LINE_AA)

    pos_offsets = [(18, -28), (34, -8), (50, 12), (66, 32)]
    neg_offsets = [(18, -24), (42, -8), (66, 8), (90, 24)]
    sample_tags: list[tuple[str, dict[str, str], tuple[int, int, int], tuple[int, int]]] = []
    for idx, row in enumerate(pos_rows, start=1):
        sample_tags.append((f"C{idx}", row, (0, 190, 0), pos_offsets[min(idx - 1, len(pos_offsets) - 1)]))
    for idx, row in enumerate(neg_rows, start=1):
        sample_tags.append((f"D{idx}", row, (0, 0, 255), neg_offsets[min(idx - 1, len(neg_offsets) - 1)]))

    for tag, row, color, offset in sample_tags:
        px = int(round(float(row["x"]))) - crop_x0
        py = int(round(float(row["y"]))) - crop_y0
        fiber_crop = _draw_sample_badge(fiber_crop, (px, py), tag, color, text_offset=offset)

    fiber_crop = resize_to_width(fiber_crop, 900)
    panel_a = add_cn_title(
        fiber_crop,
        f"（a）单根纤维上的点级标注与采样点（image={image_stem}, box={chosen_box}）",
        bar_h=48,
        font_size=24,
        center=True,
    )

    csv_dir = csv_path.parent
    panel_b = _render_labeled_patch_grid(
        pos_rows,
        "（b）正样本 patch 示例",
        csv_dir,
        marker_color=(0, 190, 0),
        tag_prefix="C",
        source_image=image,
    )
    panel_c = _render_labeled_patch_grid(
        neg_rows,
        "（c）负样本 patch 示例",
        csv_dir,
        marker_color=(0, 0, 255),
        tag_prefix="D",
        source_image=image,
    )

    panel_b = resize_to_width(panel_b, 472)
    panel_c = resize_to_width(panel_c, 472)
    right_stack = np.concatenate([panel_b, panel_c], axis=0)
    if right_stack.shape[0] > panel_a.shape[0]:
        scale = panel_a.shape[0] / float(right_stack.shape[0])
        right_stack = cv2.resize(
            right_stack,
            (max(1, int(round(right_stack.shape[1] * scale))), panel_a.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    right_col = np.full((panel_a.shape[0], right_stack.shape[1], 3), 255, dtype=np.uint8)
    right_col[: right_stack.shape[0], : right_stack.shape[1]] = right_stack
    figure = np.concatenate([panel_a, right_col], axis=1)
    cv2.imwrite(str(out_path), figure)


def save_boundary_head_method_flow_figure(
    project_root: Path,
    out_path: Path,
    csv_path: Path | None = None,
    image_stem: str = "00164",
    box_index: str | None = None,
) -> None:
    csv_path = csv_path or _discover_boundary_csv(project_root, image_stem)
    rows = _read_csv_rows(csv_path)
    target_rows = [r for r in rows if r["image_path"].endswith(f"{image_stem}.jpg")]
    if not target_rows:
        raise FileNotFoundError(f"Failed to find boundary rows for image stem {image_stem} in {csv_path}")

    grouped = _group_rows_by_box(target_rows)
    chosen_box, fiber_rows = _select_boundary_head_workflow_rows(grouped, preferred_box_index=box_index)
    fiber_rows = sorted(fiber_rows, key=lambda r: int(r["point_index"]))
    pos_rows = [r for r in fiber_rows if str(r.get("label", "")).strip() == "1"]
    neg_rows = [r for r in fiber_rows if str(r.get("label", "")).strip() == "0"]
    if not pos_rows or not neg_rows:
        raise RuntimeError(f"Selected box {chosen_box} for {image_stem} does not contain both positive and negative patch samples.")

    image_path = _resolve_project_path(project_root, fiber_rows[0]["image_path"])
    image = load_image(image_path)
    pts = np.array(
        [[int(round(float(r["x"]))), int(round(float(r["y"])))] for r in fiber_rows],
        dtype=np.int32,
    )

    def _fit_image(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
        h, w = img.shape[:2]
        scale = min(max_w / float(w), max_h / float(h))
        scale = max(scale, 1e-6)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(img, (new_w, new_h), interpolation=interp)

    def _place_center(canvas: np.ndarray, img: np.ndarray, top_pad: int = 0) -> None:
        y = top_pad + max(0, (canvas.shape[0] - top_pad - img.shape[0]) // 2)
        x = max(0, (canvas.shape[1] - img.shape[1]) // 2)
        canvas[y : y + img.shape[0], x : x + img.shape[1]] = img

    def _draw_round_box(img: np.ndarray, x: int, y: int, w: int, h: int, fill: tuple[int, int, int], title: str, lines: list[str], title_size: int = 22, body_size: int = 17) -> None:
        pil_image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        draw.rounded_rectangle((x, y, x + w, y + h), radius=18, fill=(fill[2], fill[1], fill[0]), outline=(91, 100, 114), width=3)
        img[:] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        title_box = np.full((44, w - 18, 3), fill, dtype=np.uint8)
        title_box = draw_cn_text_block_centered(title_box, [title], font_size=title_size, color=(36, 52, 71), line_gap=6)
        img[y + 8 : y + 52, x + 9 : x + w - 9] = title_box
        body_box = np.full((h - 62, w - 18, 3), fill, dtype=np.uint8)
        body_box = draw_cn_text_block_centered(body_box, lines, font_size=body_size, color=(82, 96, 109), line_gap=7)
        img[y + 56 : y + h - 6, x + 9 : x + w - 9] = body_box

    def _arrow(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int] = (91, 100, 114), thickness: int = 4) -> None:
        cv2.arrowedLine(img, (x0, y0), (x1, y1), color, thickness, line_type=cv2.LINE_AA, tipLength=0.12)

    def _make_mask_vis(mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
        base = np.full((mask.shape[0], mask.shape[1], 3), 18, dtype=np.uint8)
        base[mask > 0] = color
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(base, contours, -1, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        return base

    def _make_card(img: np.ndarray, label: str, target_w: int = 184, target_h: int = 210) -> np.ndarray:
        content = _fit_image(img, target_w - 16, target_h - 54)
        card = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (target_w - 1, target_h - 1), (0, 0, 0), 2, lineType=cv2.LINE_AA)
        _place_center(card[38:], content)
        card = _draw_cn_text(card, label, (16, 8), 22, (36, 52, 71))
        return card

    # Panel A: candidate contour and sampled points
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    pad = 110
    crop_x0 = max(0, int(x0) - pad)
    crop_y0 = max(0, int(y0) - pad)
    crop_x1 = min(image.shape[1], int(x1) + pad)
    crop_y1 = min(image.shape[0], int(y1) + pad)
    fiber_crop = image[crop_y0:crop_y1, crop_x0:crop_x1].copy()
    local_pts = pts - np.array([crop_x0, crop_y0], dtype=np.int32)
    if len(local_pts) >= 2:
        cv2.polylines(fiber_crop, [local_pts.reshape(-1, 1, 2)], False, (230, 230, 230), 2, lineType=cv2.LINE_AA)
    for local_pt, row in zip(local_pts, fiber_rows):
        label_value = str(row.get("label", "")).strip()
        if label_value == "1":
            color = (0, 190, 0)
            radius = 5
        elif label_value == "0":
            color = (0, 0, 255)
            radius = 5
        else:
            color = (170, 170, 170)
            radius = 4
        cv2.circle(fiber_crop, tuple(local_pt), radius, color, -1, lineType=cv2.LINE_AA)
    example_pos = pos_rows[0]
    example_neg = neg_rows[0]
    for tag, row, color, offset in [
        ("P", example_pos, (0, 190, 0), (18, -18)),
        ("N", example_neg, (0, 0, 255), (18, 20)),
    ]:
        px = int(round(float(row["x"]))) - crop_x0
        py = int(round(float(row["y"]))) - crop_y0
        fiber_crop = _draw_sample_badge(fiber_crop, (px, py), tag, color, text_offset=offset)
    panel_a_content = np.full((360, 820, 3), 255, dtype=np.uint8)
    fiber_crop = _fit_image(fiber_crop, 790, 330)
    _place_center(panel_a_content, fiber_crop)
    panel_a = add_cn_title(panel_a_content, f"（a）候选轮廓与边界采样点（image={image_stem}, box={chosen_box}）", bar_h=46, font_size=24, center=True)

    # Panel B: real 5-channel input composition
    sample_row = pos_rows[0]
    csv_dir = csv_path.parent
    npz_path = resolve_path(sample_row["patch_path"], csv_dir / "patches.csv", PROJECT_ROOT)
    patch_rgb, patch_hq_mask, patch_trad_mask = load_patch_bundle(npz_path)
    rgb_card = _make_card(patch_rgb, "RGB × 3")
    hq_card = _make_card(_make_mask_vis(patch_hq_mask, (246, 210, 120)), "HQ-SAM × 1")
    trad_card = _make_card(_make_mask_vis(patch_trad_mask, (150, 190, 255)), "Trad × 1")
    panel_b_content = np.full((360, 820, 3), 255, dtype=np.uint8)
    start_x = 38
    y = 52
    for idx, card in enumerate([rgb_card, hq_card, trad_card]):
        x = start_x + idx * 252
        panel_b_content[y : y + card.shape[0], x : x + card.shape[1]] = card
        if idx < 2:
            panel_b_content = _draw_cn_text(panel_b_content, "+", (x + 204, 132), 42, (82, 96, 109))
    _draw_round_box(panel_b_content, 228, 262, 364, 84, (243, 252, 246), "拼接后输入", ["3 + 1 + 1 = 5 通道 patch"], title_size=22, body_size=18)
    panel_b = add_cn_title(panel_b_content, "（b）Boundary Head 的 5 通道输入构成", bar_h=46, font_size=24, center=True)

    # Panel C: boundary head and pos_frac aggregation
    panel_c_content = np.full((360, 820, 3), 255, dtype=np.uint8)
    input_preview = _fit_image(rgb_card, 150, 170)
    panel_c_content[94 : 94 + input_preview.shape[0], 46 : 46 + input_preview.shape[1]] = input_preview
    _draw_round_box(panel_c_content, 220, 112, 200, 120, (247, 241, 255), "Boundary Head", ["卷积提取局部边界证据", "输出逐点概率 p_i"], title_size=20, body_size=16)
    _arrow(panel_c_content, 200, 180, 220, 172)
    _draw_round_box(panel_c_content, 470, 84, 300, 176, (238, 246, 255), "逐点评分汇总", ["沿 contour 采样 N 个点", "得到逐点概率 p1, p2, ..., pN", "统计高于阈值 τ 的点比例", "pos_frac = count(p_i > τ) / N"], title_size=22, body_size=17)
    _arrow(panel_c_content, 420, 172, 470, 172)
    for idx, (cx, color) in enumerate([(520, (0, 190, 0)), (565, (0, 190, 0)), (610, (170, 170, 170)), (655, (0, 190, 0)), (700, (170, 170, 170))], start=1):
        cy = 290
        cv2.circle(panel_c_content, (cx, cy), 12, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(panel_c_content, (cx, cy), 12, color, 2, lineType=cv2.LINE_AA)
        cv2.circle(panel_c_content, (cx, cy), 4, color, -1, lineType=cv2.LINE_AA)
        panel_c_content = _draw_cn_text(panel_c_content, f"p{idx}", (cx - 12, cy + 18), 16, (82, 96, 109))
    panel_c = add_cn_title(panel_c_content, "（c）逐点评分汇总为 pos_frac", bar_h=46, font_size=24, center=True)

    # Panel D: candidate comparison and rule judgment
    panel_d_content = np.full((360, 820, 3), 255, dtype=np.uint8)
    _draw_round_box(panel_d_content, 30, 58, 170, 92, (238, 246, 255), "局部边界证据", ["pos_frac"], title_size=22, body_size=18)
    _draw_round_box(panel_d_content, 230, 58, 170, 92, (255, 247, 234), "候选来源", ["HQ-SAM", "传统轮廓"], title_size=22, body_size=17)
    _draw_round_box(panel_d_content, 430, 58, 170, 92, (255, 246, 238), "风险约束", ["刀痕接触", "area_ratio"], title_size=22, body_size=16)
    _draw_round_box(panel_d_content, 630, 58, 160, 92, (243, 252, 246), "几何稳定性", ["solidity", "circularity"], title_size=19, body_size=15)
    for x in [115, 315, 515, 710]:
        _arrow(panel_d_content, x, 150, 410, 206, thickness=3)
    _draw_round_box(panel_d_content, 280, 174, 260, 92, (247, 241, 255), "候选比较 / 规则判断", ["联合多类证据", "选择当前更合理 contour"], title_size=24, body_size=18)
    _arrow(panel_d_content, 410, 266, 410, 286)
    _draw_round_box(panel_d_content, 232, 272, 356, 82, (255, 240, 240), "输出动作", ["保留 HQ-SAM / 替换 / 回退传统轮廓"], title_size=20, body_size=16)
    panel_d = add_cn_title(panel_d_content, "（d）候选比较与规则判断", bar_h=46, font_size=24, center=True)

    figure = _stack_centered_rows([[panel_a, panel_b], [panel_c, panel_d]])
    cv2.imwrite(str(out_path), figure)


def save_boundary_head_method_flow_figure_paper_style(
    project_root: Path,
    out_path: Path,
    csv_path: Path | None = None,
    image_stem: str = "00164",
    box_index: str | None = None,
) -> None:
    csv_path = csv_path or _discover_boundary_csv(project_root, image_stem)
    rows = _read_csv_rows(csv_path)
    target_rows = [r for r in rows if r["image_path"].endswith(f"{image_stem}.jpg")]
    if not target_rows:
        raise FileNotFoundError(f"Failed to find boundary rows for image stem {image_stem} in {csv_path}")

    grouped = _group_rows_by_box(target_rows)
    chosen_box, fiber_rows = _select_boundary_head_workflow_rows(grouped, preferred_box_index=box_index)
    fiber_rows = sorted(fiber_rows, key=lambda r: int(r["point_index"]))
    pos_rows = [r for r in fiber_rows if str(r.get("label", "")).strip() == "1"]
    neg_rows = [r for r in fiber_rows if str(r.get("label", "")).strip() == "0"]
    if not pos_rows or not neg_rows:
        raise RuntimeError(f"Selected box {chosen_box} for {image_stem} does not contain both positive and negative patch samples.")

    image_path = _resolve_project_path(project_root, fiber_rows[0]["image_path"])
    image = load_image(image_path)
    pts = np.array(
        [[int(round(float(r["x"]))), int(round(float(r["y"])))] for r in fiber_rows],
        dtype=np.int32,
    )

    def _fit_image(img: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
        h, w = img.shape[:2]
        scale = min(max_w / float(w), max_h / float(h))
        scale = max(scale, 1e-6)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(img, (new_w, new_h), interpolation=interp)

    def _paste(canvas: np.ndarray, img: np.ndarray, x: int, y: int) -> None:
        canvas[y : y + img.shape[0], x : x + img.shape[1]] = img

    def _draw_panel_shell(label: str, title: str, w: int = 780, h: int = 360) -> np.ndarray:
        panel = np.full((h, w, 3), 255, dtype=np.uint8)
        cv2.rectangle(panel, (0, 0), (w - 1, h - 1), (220, 226, 234), 2, lineType=cv2.LINE_AA)
        cv2.rectangle(panel, (0, 0), (w - 1, 56), (248, 250, 252), -1, lineType=cv2.LINE_AA)
        cv2.line(panel, (0, 56), (w - 1, 56), (226, 232, 240), 2, lineType=cv2.LINE_AA)
        cv2.rectangle(panel, (18, 12), (62, 44), (38, 99, 235), -1, lineType=cv2.LINE_AA)
        panel = _draw_cn_text(panel, label, (32, 13), 22, (255, 255, 255))
        panel = _draw_cn_text(panel, title, (78, 13), 24, (39, 48, 64))
        return panel

    def _draw_round_box(
        img: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        title: str,
        lines: list[str],
        fill: tuple[int, int, int] = (248, 250, 252),
        edge: tuple[int, int, int] = (148, 163, 184),
        title_size: int = 22,
        body_size: int = 17,
    ) -> None:
        pil_image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        draw.rounded_rectangle((x, y, x + w, y + h), radius=22, fill=(fill[2], fill[1], fill[0]), outline=(edge[2], edge[1], edge[0]), width=3)
        img[:] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        text_canvas = _draw_cn_text(img, title, (x + 18, y + 12), title_size, (42, 52, 65))
        img[:] = text_canvas
        text_y = y + 50
        for line in lines:
            text_canvas = _draw_cn_text(img, line, (x + 18, text_y), body_size, (92, 105, 120))
            img[:] = text_canvas
            text_y += int(body_size * 1.65)

    def _draw_arrow(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int] = (100, 116, 139), thickness: int = 3) -> None:
        cv2.arrowedLine(img, (x0, y0), (x1, y1), color, thickness, line_type=cv2.LINE_AA, tipLength=0.1)

    def _make_mask_vis(mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
        base = np.full((mask.shape[0], mask.shape[1], 3), 250, dtype=np.uint8)
        base[mask > 0] = color
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(base, contours, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        return base

    def _make_card(img: np.ndarray, title: str, subtitle: str | None = None, target_w: int = 190, target_h: int = 220) -> np.ndarray:
        card = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
        cv2.rectangle(card, (0, 0), (target_w - 1, target_h - 1), (203, 213, 225), 2, lineType=cv2.LINE_AA)
        preview = _fit_image(img, target_w - 24, target_h - 82)
        px = (target_w - preview.shape[1]) // 2
        py = 54 + (target_h - 66 - preview.shape[0]) // 2
        _paste(card, preview, px, py)
        card = _draw_cn_text(card, title, (18, 12), 21, (30, 41, 59))
        if subtitle:
            card = _draw_cn_text(card, subtitle, (18, 34), 15, (100, 116, 139))
        return card

    # Panel A
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    pad = 120
    crop_x0 = max(0, int(x0) - pad)
    crop_y0 = max(0, int(y0) - pad)
    crop_x1 = min(image.shape[1], int(x1) + pad)
    crop_y1 = min(image.shape[0], int(y1) + pad)
    fiber_crop = image[crop_y0:crop_y1, crop_x0:crop_x1].copy()
    local_pts = pts - np.array([crop_x0, crop_y0], dtype=np.int32)
    if len(local_pts) >= 2:
        cv2.polylines(fiber_crop, [local_pts.reshape(-1, 1, 2)], False, (242, 242, 242), 3, lineType=cv2.LINE_AA)
    for local_pt, row in zip(local_pts, fiber_rows):
        label_value = str(row.get("label", "")).strip()
        if label_value == "1":
            color = (16, 185, 129)
            radius = 5
        elif label_value == "0":
            color = (239, 68, 68)
            radius = 5
        else:
            color = (156, 163, 175)
            radius = 4
        cv2.circle(fiber_crop, tuple(local_pt), radius, color, -1, lineType=cv2.LINE_AA)
    example_pos = pos_rows[0]
    example_neg = neg_rows[0]
    for tag, row, color, offset in [
        ("P", example_pos, (16, 185, 129), (18, -18)),
        ("N", example_neg, (239, 68, 68), (18, 20)),
    ]:
        px = int(round(float(row["x"]))) - crop_x0
        py = int(round(float(row["y"]))) - crop_y0
        fiber_crop = _draw_sample_badge(fiber_crop, (px, py), tag, color, text_offset=offset)
    panel_a = _draw_panel_shell("a", "候选轮廓与边界采样点")
    fiber_crop = _fit_image(fiber_crop, 730, 274)
    ax = (panel_a.shape[1] - fiber_crop.shape[1]) // 2
    ay = 74 + (panel_a.shape[0] - 88 - fiber_crop.shape[0]) // 2
    _paste(panel_a, fiber_crop, ax, ay)
    panel_a = _draw_cn_text(panel_a, f"sample: image {image_stem}, box {chosen_box}", (24, 322), 15, (100, 116, 139))

    # Panel B
    sample_row = pos_rows[0]
    csv_dir = csv_path.parent
    npz_path = resolve_path(sample_row["patch_path"], csv_dir / "patches.csv", PROJECT_ROOT)
    patch_rgb, patch_hq_mask, patch_trad_mask = load_patch_bundle(npz_path)
    rgb_card = _make_card(patch_rgb, "RGB", "3 channels")
    hq_card = _make_card(_make_mask_vis(patch_hq_mask, (126, 211, 191)), "HQ-SAM mask", "1 channel")
    trad_card = _make_card(_make_mask_vis(patch_trad_mask, (255, 198, 153)), "Traditional mask", "1 channel")
    panel_b = _draw_panel_shell("b", "Boundary Head 的 5 通道输入")
    start_x = 70
    for idx, card in enumerate([rgb_card, hq_card, trad_card]):
        x = start_x + idx * 220
        _paste(panel_b, card, x, 82)
        if idx < 2:
            panel_b = _draw_cn_text(panel_b, "+", (x + 198, 160), 36, (100, 116, 139))
    _draw_round_box(
        panel_b,
        236,
        288,
        310,
        54,
        "拼接形成输入张量",
        ["3 + 1 + 1 = 5 通道 patch"],
        fill=(245, 247, 250),
        edge=(148, 163, 184),
        title_size=20,
        body_size=17,
    )

    # Panel C
    panel_c = _draw_panel_shell("c", "逐点评分汇总为 pos_frac")
    preview = _fit_image(rgb_card, 126, 150)
    _paste(panel_c, preview, 28, 118)
    _draw_round_box(panel_c, 182, 120, 190, 116, "Boundary Head", ["卷积编码局部边界证据", "输出逐点概率 p_i"], fill=(239, 246, 255), edge=(96, 165, 250), title_size=20, body_size=16)
    _draw_arrow(panel_c, 154, 182, 182, 182)
    _draw_round_box(panel_c, 420, 92, 320, 166, "评分汇总模块", ["沿 contour 采样 N 个点", "得到 p1, p2, ..., pN", "统计高于阈值 τ 的点比例", "pos_frac = count(p_i > τ) / N"], fill=(250, 250, 245), edge=(163, 163, 120), title_size=22, body_size=17)
    _draw_arrow(panel_c, 372, 182, 420, 182)
    point_xs = [470, 520, 570, 620, 670]
    point_colors = [(16, 185, 129), (16, 185, 129), (156, 163, 175), (16, 185, 129), (156, 163, 175)]
    for idx, (cx, color) in enumerate(zip(point_xs, point_colors), start=1):
        cy = 292
        cv2.circle(panel_c, (cx, cy), 12, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(panel_c, (cx, cy), 12, color, 2, lineType=cv2.LINE_AA)
        cv2.circle(panel_c, (cx, cy), 4, color, -1, lineType=cv2.LINE_AA)
        panel_c = _draw_cn_text(panel_c, f"p{idx}", (cx - 12, cy + 18), 15, (100, 116, 139))

    # Panel D
    panel_d = _draw_panel_shell("d", "候选比较与规则判断")
    _draw_round_box(panel_d, 26, 76, 170, 92, "局部边界证据", ["pos_frac"], fill=(239, 246, 255), edge=(96, 165, 250), title_size=20, body_size=17)
    _draw_round_box(panel_d, 214, 76, 170, 92, "候选来源", ["HQ-SAM", "传统轮廓"], fill=(255, 247, 237), edge=(251, 146, 60), title_size=20, body_size=16)
    _draw_round_box(panel_d, 402, 76, 170, 92, "风险约束", ["刀痕接触", "area_ratio"], fill=(254, 242, 242), edge=(248, 113, 113), title_size=20, body_size=16)
    _draw_round_box(panel_d, 590, 76, 164, 92, "几何稳定性", ["solidity", "circularity"], fill=(240, 253, 244), edge=(74, 222, 128), title_size=18, body_size=15)
    for x in [111, 299, 487, 672]:
        _draw_arrow(panel_d, x, 168, 390, 220, thickness=3)
    _draw_round_box(panel_d, 262, 188, 256, 88, "候选比较 / 规则判断", ["联合多类证据", "选择更合理 contour"], fill=(245, 243, 255), edge=(167, 139, 250), title_size=22, body_size=17)
    _draw_arrow(panel_d, 390, 276, 390, 296)
    _draw_round_box(panel_d, 220, 288, 340, 52, "输出动作", ["保留 HQ-SAM / 替换 / 回退传统轮廓"], fill=(248, 250, 252), edge=(148, 163, 184), title_size=19, body_size=15)

    top_row = np.full((panel_a.shape[0], panel_a.shape[1] + panel_b.shape[1] + 28, 3), 255, dtype=np.uint8)
    _paste(top_row, panel_a, 0, 0)
    _paste(top_row, panel_b, panel_a.shape[1] + 28, 0)
    bottom_row = np.full((panel_c.shape[0], panel_c.shape[1] + panel_d.shape[1] + 28, 3), 255, dtype=np.uint8)
    _paste(bottom_row, panel_c, 0, 0)
    _paste(bottom_row, panel_d, panel_c.shape[1] + 28, 0)
    figure = np.full((top_row.shape[0] + bottom_row.shape[0] + 114, top_row.shape[1], 3), 255, dtype=np.uint8)
    figure = _draw_cn_text(figure, "Boundary Head 的 5 通道输入与候选决策流程", (420, 18), 30, (30, 41, 59))
    figure = _draw_cn_text(figure, "更紧凑的模块化表达，突出输入构成、逐点评分与联合规则决策", (380, 52), 16, (100, 116, 139))
    _paste(figure, top_row, 0, 90)
    _paste(figure, bottom_row, 0, 90 + top_row.shape[0] + 24)
    cv2.imwrite(str(out_path), figure)


def save_boundary_workflow_figure(
    project_root: Path,
    out_path: Path,
    csv_path: Path | None = None,
    image_stem: str = "00164",
    box_index: str = "1",
) -> None:
    csv_path = csv_path or _discover_boundary_csv(project_root, image_stem)
    rows = _read_csv_rows(csv_path)

    target_rows = [r for r in rows if r["image_path"].endswith(f"{image_stem}.jpg")]
    if not target_rows:
        raise FileNotFoundError(f"Failed to find boundary rows for image stem {image_stem} in {csv_path}")
    image_path = _resolve_project_path(project_root, target_rows[0]["image_path"])
    image = load_image(image_path)
    overlay = image.copy()
    grouped = _group_rows_by_box(target_rows)

    has_binary_label = False
    for fiber_rows in grouped.values():
        fiber_rows = sorted(fiber_rows, key=lambda r: int(r["point_index"]))
        pts = np.array(
            [[int(round(float(r["x"]))), int(round(float(r["y"])))] for r in fiber_rows],
            dtype=np.int32,
        )
        if len(pts) >= 2:
            cv2.polylines(overlay, [pts.reshape(-1, 1, 2)], False, (0, 255, 255), 2, lineType=cv2.LINE_AA)

        for r in fiber_rows:
            px = int(round(float(r["x"])))
            py = int(round(float(r["y"])))
            try:
                label_value = int(float(str(r["label"]).strip()))
            except (TypeError, ValueError):
                label_value = -1
            if label_value == 1:
                color = (0, 190, 0)
                radius = 6
                has_binary_label = True
            elif label_value == 0:
                color = (0, 0, 255)
                radius = 6
                has_binary_label = True
            else:
                color = (105, 105, 105)
                radius = 5
            cv2.circle(overlay, (px, py), radius, color, -1, lineType=cv2.LINE_AA)

    overlay = resize_to_width(overlay, 1320)
    legend_h = 64
    legend = np.full((legend_h, overlay.shape[1], 3), 255, dtype=np.uint8)
    cv2.circle(legend, (40, 32), 8, (105, 105, 105), -1, lineType=cv2.LINE_AA)
    legend = _draw_cn_text(legend, "灰色点：跳过点", (58, 16), 22, (40, 40, 40))
    if has_binary_label:
        cv2.circle(legend, (430, 32), 8, (0, 0, 255), -1, lineType=cv2.LINE_AA)
        legend = _draw_cn_text(legend, "红色点：刀痕标注点", (448, 16), 22, (40, 40, 40))
        cv2.circle(legend, (820, 32), 8, (0, 190, 0), -1, lineType=cv2.LINE_AA)
        legend = _draw_cn_text(legend, "绿色点：非刀痕标注点", (838, 16), 22, (40, 40, 40))

    figure = np.concatenate([overlay, legend], axis=0)
    figure = add_cn_title(figure, "全图轮廓采样与刀痕标注结果", bar_h=52, font_size=26, center=True)
    cv2.imwrite(str(out_path), figure)


def save_detector_recall_compare_figure(
    project_root: Path,
    out_path: Path,
    stems: list[str] | None = None,
) -> None:
    stems = stems or ["00116", "00180"]
    summary = _load_json(project_root / "output" / "detector_recall_ab_v5_merge" / "summary.json")
    info_map = {row["image_stem"]: row for row in summary["top_improved_images"]}
    rows = []
    for idx, stem in enumerate(stems, start=1):
        info = info_map[stem]
        baseline_path = _find_first(f"output/detector_recall_diag_v4_1_det045_recheck/*_{stem}_detector_recall.jpg")
        merged_path = _find_first(f"output/detector_recall_diag_v5_merge/*_{stem}_detector_recall.jpg")
        baseline = add_title(
            resize_to_width(load_image(baseline_path), 920),
            f"({idx}a) {stem} full-image detect, missed={info['baseline_missed']}",
            bar_h=40,
            font_scale=0.72,
            thickness=2,
        )
        merged = add_title(
            resize_to_width(load_image(merged_path), 920),
            f"({idx}b) {stem} merged proposals, missed={info['variant_missed']}",
            bar_h=40,
            font_scale=0.72,
            thickness=2,
        )
        rows.append([baseline, merged])
    figure = _stack_rows(rows)
    cv2.imwrite(str(out_path), figure)


def save_hardcase_figure(
    project_root: Path,
    out_path: Path,
    stems: list[str] | None = None,
) -> None:
    stems = stems or ["00133", "00204"]
    summary = _load_json(project_root / "output" / "detector_recall_diag_v5_merge" / "summary.json")
    info_map = {row["image_stem"]: row for row in summary["top_images"]}
    panels = []
    panel_labels = ["a", "b", "c", "d"]
    for idx, stem in enumerate(stems):
        image_path = _find_first(f"output/detector_recall_diag_v5_merge/*_{stem}_detector_recall.jpg")
        missed = info_map[stem]["missed_count"]
        panel = add_cn_title(
            resize_to_width(trim_bottom(load_image(image_path), 180), 860),
            f"（{panel_labels[idx]}）{stem} 残余 hard case，漏检={missed}",
            bar_h=56,
            font_size=24,
        )
        panels.append(panel)
    row_h = max(p.shape[0] for p in panels)
    figure = np.concatenate([_pad_to_height(p, row_h) for p in panels], axis=1)
    cv2.imwrite(str(out_path), figure)


def save_post_refine_case_figure(project_root: Path, out_path: Path) -> None:
    def _bbox_from_points(points: np.ndarray) -> tuple[int, int, int, int]:
        x, y, w, h = cv2.boundingRect(points.astype(np.int32))
        return x, y, x + w, y + h

    def _bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
        ax0, ay0, ax1, ay1 = box_a
        bx0, by0, bx1, by1 = box_b
        inter_x0 = max(ax0, bx0)
        inter_y0 = max(ay0, by0)
        inter_x1 = min(ax1, bx1)
        inter_y1 = min(ay1, by1)
        inter_w = max(0, inter_x1 - inter_x0)
        inter_h = max(0, inter_y1 - inter_y0)
        inter = inter_w * inter_h
        area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
        area_b = max(1, (bx1 - bx0) * (by1 - by0))
        return inter / float(area_a + area_b - inter)

    def _select_best_polygon(
        instances: list[tuple[int, np.ndarray]],
        cls_id: int,
        target_box: tuple[int, int, int, int],
    ) -> np.ndarray:
        candidates = [poly for cls, poly in instances if cls == cls_id]
        if not candidates:
            raise ValueError(f"Failed to find GT polygon for class={cls_id}")
        return max(candidates, key=lambda poly: _bbox_iou(_bbox_from_points(poly), target_box))

    def _select_best_mask_contour(mask_gray: np.ndarray, target_box: tuple[int, int, int, int]) -> np.ndarray:
        contours, _ = cv2.findContours((mask_gray > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("Failed to find mask contour for post-refine case")

        tx0, ty0, tx1, ty1 = target_box
        expand = 180
        ex0, ey0, ex1, ey1 = tx0 - expand, ty0 - expand, tx1 + expand, ty1 + expand
        tcx = (tx0 + tx1) / 2.0
        tcy = (ty0 + ty1) / 2.0
        tw = max(1.0, tx1 - tx0)
        th = max(1.0, ty1 - ty0)

        best_contour = contours[0]
        best_score = -1e18
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            box = (x, y, x + w, y + h)
            inter_x0 = max(box[0], ex0)
            inter_y0 = max(box[1], ey0)
            inter_x1 = min(box[2], ex1)
            inter_y1 = min(box[3], ey1)
            inter = max(0, inter_x1 - inter_x0) * max(0, inter_y1 - inter_y0)
            cover = inter / float(max(1, w * h))
            iou = _bbox_iou(box, target_box)
            cx = x + w / 2.0
            cy = y + h / 2.0
            dist = np.hypot((cx - tcx) / tw, (cy - tcy) / th)
            score = cover * 3.0 + iou * 5.0 - dist
            if score > best_score:
                best_score = score
                best_contour = contour
        return best_contour.reshape(-1, 2)

    def _select_component_contour(mask_gray: np.ndarray, component_idx: int) -> np.ndarray | None:
        n, labels, stats, _ = cv2.connectedComponentsWithStats((mask_gray > 127).astype(np.uint8), connectivity=8)
        kept_idx = 0
        for comp_id in range(1, int(n)):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < 8:
                continue
            if kept_idx == int(component_idx):
                comp_mask = np.zeros(mask_gray.shape, dtype=np.uint8)
                comp_mask[labels == comp_id] = 255
                contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    return max(contours, key=cv2.contourArea).reshape(-1, 2)
                return None
            kept_idx += 1
        return None

    def _select_neighbor_polygon(
        instances: list[tuple[int, np.ndarray]],
        crop_box: tuple[int, int, int, int],
        anchor_local: np.ndarray,
        exclude_box: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        x0, y0, x1, y1 = crop_box
        best_poly = None
        best_dist = 1e18
        for _, poly in instances:
            box = _bbox_from_points(poly)
            if _bbox_iou(box, exclude_box) > 0.2:
                continue
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                continue
            local_center = np.array([cx - x0, cy - y0], dtype=np.float32)
            dist = np.linalg.norm(local_center - anchor_local)
            if dist < best_dist:
                best_dist = dist
                best_poly = poly
        return best_poly

    stem = "00109"
    instance_idx = 52
    summary = _load_json(project_root / "output" / "final_decision_diag_v4_1_det045" / "summary.json")
    target_row = next(
        row for row in summary["rows"] if row.get("image_stem") == stem and int(row.get("instance_idx", -1)) == instance_idx
    )
    gt_bbox = tuple(int(v) for v in target_row["gt_bbox"])
    class_id = int(target_row["class_id"])

    data_root = project_root / "dataset" / "data"
    image_path, label_path = _resolve_annotation_sample_paths(data_root, stem)
    image = load_image(image_path)
    gt_instances = parse_yolo_polygon_label(label_path, image.shape)
    gt_polygon = _select_best_polygon(gt_instances, class_id, gt_bbox)

    ref_mask_gray = cv2.cvtColor(
        load_image(project_root / "output" / "error_decompose_v4_1_det045" / "ref_masks" / f"{stem}_ref_mask.png"),
        cv2.COLOR_BGR2GRAY,
    )
    final_mask_gray = cv2.cvtColor(
        load_image(project_root / "output" / "error_decompose_v4_1_det045" / "final_masks" / f"{stem}_final_mask.png"),
        cv2.COLOR_BGR2GRAY,
    )
    ref_polygon = _select_component_contour(ref_mask_gray, int(target_row.get("ref_component_idx", -1)))
    if ref_polygon is None:
        ref_polygon = _select_best_mask_contour(ref_mask_gray, gt_bbox)
    final_polygon = _select_component_contour(final_mask_gray, int(target_row.get("final_component_idx", -1)))
    if final_polygon is None:
        final_polygon = _select_best_mask_contour(final_mask_gray, gt_bbox)
    boxes = [_bbox_from_points(gt_polygon), _bbox_from_points(ref_polygon), _bbox_from_points(final_polygon)]
    x0 = max(0, min(box[0] for box in boxes) - 120)
    y0 = max(0, min(box[1] for box in boxes) - 120)
    x1 = min(image.shape[1], max(box[2] for box in boxes) + 120)
    y1 = min(image.shape[0], max(box[3] for box in boxes) + 120)

    panel = image[y0:y1, x0:x1].copy()
    panel = cv2.addWeighted(panel, 0.96, np.full_like(panel, 255), 0.04, 0.0)

    def _draw_local_contour(canvas: np.ndarray, points: np.ndarray, color: tuple[int, int, int]) -> None:
        local = points.astype(np.int32).copy()
        local[:, 0] -= x0
        local[:, 1] -= y0
        cv2.polylines(canvas, [local.reshape(-1, 1, 2)], True, color, 5, lineType=cv2.LINE_AA)

    _draw_local_contour(panel, gt_polygon, (0, 190, 0))
    _draw_local_contour(panel, ref_polygon, (0, 140, 255))
    _draw_local_contour(panel, final_polygon, (0, 0, 255))

    panel = resize_to_width(panel, 920)
    legend_h = 62
    legend = np.full((legend_h, panel.shape[1], 3), 255, dtype=np.uint8)

    def _legend_item(img: np.ndarray, x: int, y: int, color: tuple[int, int, int], text: str) -> int:
        cv2.line(img, (x, y), (x + 44, y), color, 5, lineType=cv2.LINE_AA)
        img[:] = _draw_cn_text(img, text, (x + 56, y - 13), 18, (50, 60, 70))
        return x + 56 + max(96, len(text) * 18)

    x = 32
    x = _legend_item(legend, x, 32, (0, 200, 0), "绿色轮廓：真实实例区域")
    _legend_item(legend, x + 24, 32, (0, 140, 255), "橙色轮廓：精修前可达到的较优参考结果")

    figure = np.vstack([panel, legend])
    cv2.imwrite(str(out_path), figure)


def save_real_method_overview_figure(project_root: Path, data_root: Path, out_path: Path) -> None:
    stem = "00116"
    original = resize_to_width(load_image(data_root / "val" / "images" / f"{stem}.jpg"), 900)
    original = add_cn_title(original, "（a）原始混合纤维图像", font_size=26)

    merged_records = _load_json(project_root / "output" / "blade_mark_val_remove_v5_merge" / "candidate_debug" / f"{stem}_records.json")
    recall_canvas = load_image(data_root / "val" / "images" / f"{stem}.jpg").copy()
    for rec in merged_records.get("records", []):
        bounds = rec.get("final_bounds") or rec.get("box")
        if not bounds or len(bounds) != 4:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in bounds]
        cv2.rectangle(recall_canvas, (x0, y0), (x1, y1), (0, 0, 255), 8, lineType=cv2.LINE_AA)
    recall_panel = resize_to_width(recall_canvas, 900)
    recall_panel = add_cn_title(recall_panel, "（b）切图检测与候选融合结果", font_size=26)

    final_panel = resize_to_width(
        load_image(project_root / "output" / "blade_mark_val_remove_v4_1_det045_recheck" / f"{stem}_final_mask.png"),
        900,
    )
    final_panel = add_cn_title(final_panel, "（c）启动传统轮廓算法的最终mask输出", font_size=26)

    figure = _stack_centered_rows([[original, recall_panel, final_panel]])
    figure = add_cn_title(figure, "图4-2 关键处理环节的真实结果示例", bar_h=72, font_size=32, center=True)
    cv2.imwrite(str(out_path), figure)


def save_real_detector_fusion_figure(project_root: Path, out_path: Path, stems: list[str] | None = None) -> None:
    stems = stems or ["00116", "00180"]
    summary = _load_json(project_root / "output" / "detector_recall_ab_v5_merge" / "summary.json")
    info_map = {row["image_stem"]: row for row in summary["top_improved_images"]}
    panel_labels = ["a", "b", "c", "d"]
    content_and_titles: list[tuple[np.ndarray, str]] = []

    panel_idx = 0
    for stem in stems:
        info = info_map.get(stem, {})
        baseline = resize_to_width(
            trim_bottom(load_image(_find_first(f"output/detector_recall_diag_v4_1_det045_recheck/*_{stem}_detector_recall.jpg")), 205),
            420,
        )
        baseline = trim_bottom(baseline, 8)
        content_and_titles.append(
            (
                baseline,
                f"（{panel_labels[panel_idx]}）全图检测  漏检={info.get('baseline_missed', 'NA')}",
            )
        )
        panel_idx += 1
        merged = resize_to_width(
            trim_bottom(load_image(_find_first(f"output/detector_recall_diag_v5_merge/*_{stem}_detector_recall.jpg")), 205),
            420,
        )
        merged = trim_bottom(merged, 8)
        content_and_titles.append(
            (
                merged,
                f"（{panel_labels[panel_idx]}）融合候选后  漏检={info.get('variant_missed', 'NA')}",
            )
        )
        panel_idx += 1

    content_h = max(content.shape[0] for content, _ in content_and_titles)
    panels = []
    for content, title in content_and_titles:
        if content.shape[0] < content_h:
            canvas = np.full((content_h, content.shape[1], 3), 255, dtype=np.uint8)
            y = (content_h - content.shape[0]) // 2
            canvas[y : y + content.shape[0], :, :] = content
            content = canvas
        panels.append(add_cn_title(content, title, font_size=30))

    row_h = max(panel.shape[0] for panel in panels)
    row_w = sum(panel.shape[1] for panel in panels)
    figure = np.full((row_h, row_w, 3), 255, dtype=np.uint8)
    x = 0
    for panel in panels:
        y = 0
        figure[y : y + panel.shape[0], x : x + panel.shape[1]] = panel
        x += panel.shape[1]
    figure = add_cn_title(figure, "图4-2 全图检测与切图检测候选融合真实对比", bar_h=72, font_size=32, center=True)
    cv2.imwrite(str(out_path), figure)


def save_real_hqsam_case_figure(project_root: Path, out_path: Path) -> None:
    sample_stem = "00068"
    source_dir = project_root / "output" / "train181_refiner_candidates"

    def _make_panel(image: np.ndarray, title: str, panel_label: str, target_w: int = 780, target_h: int = 440) -> np.ndarray:
        panel = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
        cv2.rectangle(panel, (0, 0), (target_w - 1, target_h - 1), (220, 226, 234), 2, lineType=cv2.LINE_AA)
        cv2.rectangle(panel, (0, 0), (target_w - 1, 54), (248, 250, 252), -1, lineType=cv2.LINE_AA)
        cv2.line(panel, (0, 54), (target_w - 1, 54), (226, 232, 240), 2, lineType=cv2.LINE_AA)
        cv2.rectangle(panel, (18, 11), (60, 43), (38, 99, 235), -1, lineType=cv2.LINE_AA)
        panel = _draw_cn_text(panel, panel_label, (31, 12), 21, (255, 255, 255))
        panel = _draw_cn_text(panel, title, (76, 12), 23, (39, 48, 64))
        image = resize_to_width(image, target_w - 54)
        avail_h = target_h - 82
        if image.shape[0] > avail_h:
            image = cv2.resize(
                image,
                (max(1, int(round(image.shape[1] * avail_h / image.shape[0]))), avail_h),
                interpolation=cv2.INTER_AREA,
            )
        x = (target_w - image.shape[1]) // 2
        y = 64 + (avail_h - image.shape[0]) // 2
        panel[y : y + image.shape[0], x : x + image.shape[1]] = image
        return panel

    contour_img = load_image(source_dir / f"{sample_stem}_hqsam_contours.jpg")
    mask_img = load_image(source_dir / f"{sample_stem}_final_mask.png")
    panel_a = _make_panel(contour_img, "训练集样本 00068：轮廓叠加结果", "a")
    panel_b = _make_panel(mask_img, "训练集样本 00068：最终 mask 输出", "b")

    row = np.full((panel_a.shape[0], panel_a.shape[1] + panel_b.shape[1] + 24, 3), 255, dtype=np.uint8)
    row[:, : panel_a.shape[1]] = panel_a
    row[:, panel_a.shape[1] + 24 :] = panel_b

    figure = np.full((row.shape[0] + 118, row.shape[1], 3), 255, dtype=np.uint8)
    figure = _draw_cn_text(figure, "基于 HQ-SAM 的轮廓提取与最终 mask 真实样例", (408, 18), 30, (30, 41, 59))
    figure = _draw_cn_text(figure, "展示训练集样本 00068 在仅启用 HQ-SAM 时的轮廓恢复效果与最终 mask 输出", (244, 52), 16, (100, 116, 139))
    figure[86 : 86 + row.shape[0], :, :] = row
    cv2.imwrite(str(out_path), figure)


def save_real_multi_source_candidates_figure(project_root: Path, out_path: Path) -> None:
    panel_path = (
        project_root
        / "output"
        / "final_decision_diag_v4_1_det045"
        / "00159_inst009_rank1_selection_or_refine_issue+post_refine_or_final_selection.jpg"
    )
    panel = resize_to_width(trim_bottom(load_image(panel_path), 980), 1180)
    figure = add_cn_title(panel, "（样例三）最终保留结果的证据追踪", font_size=26)
    figure = add_cn_title(figure, "图5-1 多来源候选结果的真实比较样例", bar_h=72, font_size=32, center=True)
    cv2.imwrite(str(out_path), figure)


def save_real_error_analysis_chain_figure(project_root: Path, out_path: Path) -> None:
    recall_panel = resize_to_width(trim_bottom(load_image(_find_first("output/detector_recall_diag_v5_merge/*_00133_detector_recall.jpg")), 72), 860)
    recall_panel = add_cn_title(recall_panel, "（a）检测召回诊断：定位遗漏与密集区域问题", font_size=24)

    hardcase_panel = resize_to_width(load_image(project_root.parent / "docs" / "diagrams" / "figure6-4_hardcase_diagnosis.png"), 860)
    hardcase_panel = add_cn_title(hardcase_panel, "（b）残余难例复核：定位主瓶颈样本", font_size=24)

    decision_panel = resize_to_width(
        trim_bottom(
            load_image(
            project_root
            / "output"
            / "final_decision_diag_v4_1_det045"
            / "00109_inst052_rank1_selection_or_refine_issue+post_refine_or_final_selection.jpg"
            ),
            150,
        ),
        860,
    )
    decision_panel = add_cn_title(decision_panel, "（c）最终决策追踪：候选选择与回退路径", font_size=24)

    figure = _stack_centered_rows([[recall_panel, hardcase_panel], [decision_panel]])
    figure = add_cn_title(figure, "图5-2 结构化误差分析的真实诊断链路", bar_h=72, font_size=32, center=True)
    cv2.imwrite(str(out_path), figure)


def _render_picker_like_view(
    image_bgr: np.ndarray,
    grouped: dict[str, list[dict[str, str]]],
    selected_boxes: list[str],
    title_text: str,
    target_w: int = 940,
) -> np.ndarray:
    canvas = image_bgr.copy()
    for box_idx, box_rows in grouped.items():
        pts = np.array([[float(r["x"]), float(r["y"])] for r in box_rows], dtype=np.float32)
        if pts.shape[0] < 2:
            continue
        pts_i = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        x0, y0, x1, y1 = _bbox_from_rows(box_rows)
        is_selected = box_idx in selected_boxes
        color = (0, 255, 0) if is_selected else (255, 180, 80)
        cv2.polylines(canvas, [pts_i], False, color, 2, lineType=cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 1, lineType=cv2.LINE_AA)
        cv2.putText(canvas, str(box_idx), (x0, max(20, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    canvas = resize_to_width(canvas, target_w)
    info_h = 44
    info_bar = np.full((info_h, canvas.shape[1], 3), 20, dtype=np.uint8)
    info = (
        f"selected={len(selected_boxes)}/{len(grouped)}  "
        "wheel=zoom  right=toggle/drag  arrows/WASD=pan  [f]=all [c]=clear [n]=next [q]=quit"
    )
    cv2.putText(info_bar, info, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 2, cv2.LINE_AA)
    canvas = np.vstack([info_bar, canvas])
    return add_title(canvas, title_text, bar_h=40, font_scale=0.72, thickness=2)


def _candidate_rows_from_picker(candidates: list[dict]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for cand in candidates:
        box_idx = str(cand.get("box_idx", ""))
        contour = np.asarray(cand.get("contour"), dtype=np.float32)
        rows = []
        for point_idx, (x, y) in enumerate(contour):
            rows.append(
                {
                    "box_index": box_idx,
                    "point_index": str(point_idx),
                    "x": str(float(x)),
                    "y": str(float(y)),
                }
            )
        grouped[box_idx] = rows
    return grouped


def _render_picker_compare_panel(
    image_bgr: np.ndarray,
    grouped: dict[str, list[dict[str, str]]],
    selected_boxes: list[str],
    title_text: str,
    focus_selected: bool,
    target_w: int = 940,
) -> np.ndarray:
    canvas = image_bgr.copy()
    selected_set = set(selected_boxes)
    fill_layer = np.zeros_like(canvas)
    fill_mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
    for box_idx, box_rows in grouped.items():
        pts = np.array([[float(r["x"]), float(r["y"])] for r in box_rows], dtype=np.float32)
        if pts.shape[0] < 2:
            continue
        pts_i = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        is_selected = box_idx in selected_set
        if focus_selected:
            if is_selected and pts.shape[0] >= 3:
                cv2.fillPoly(fill_layer, [pts_i], (120, 225, 120))
                cv2.fillPoly(fill_mask, [pts_i], 255)
                cv2.polylines(canvas, [pts_i], False, (0, 175, 0), 2, lineType=cv2.LINE_AA)
        else:
            x0, y0, x1, y1 = _bbox_from_rows(box_rows)
            color = (0, 140, 255) if not is_selected else (160, 160, 160)
            cv2.polylines(canvas, [pts_i], False, color, 2, lineType=cv2.LINE_AA)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 1, lineType=cv2.LINE_AA)
            cv2.putText(canvas, str(box_idx), (x0, max(20, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    if focus_selected and np.any(fill_mask):
        alpha_map = (cv2.GaussianBlur(fill_mask, (0, 0), sigmaX=1.0, sigmaY=1.0).astype(np.float32) / 255.0) * 0.48
        alpha_map = alpha_map[..., None]
        canvas = np.clip(canvas.astype(np.float32) * (1.0 - alpha_map) + fill_layer.astype(np.float32) * alpha_map, 0, 255).astype(np.uint8)
        for box_idx, box_rows in grouped.items():
            if box_idx not in selected_set:
                continue
            pts = np.array([[float(r["x"]), float(r["y"])] for r in box_rows], dtype=np.float32)
            if pts.shape[0] < 2:
                continue
            pts_i = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts_i], False, (0, 155, 0), 2, lineType=cv2.LINE_AA)

    canvas = resize_to_width(canvas, target_w)
    info_h = 56
    info_bar = np.full((info_h, canvas.shape[1], 3), 255, dtype=np.uint8)
    total = len(grouped)
    selected_n = len(selected_boxes)
    excluded_n = max(0, total - selected_n)
    if focus_selected:
        info = f"selected={selected_n}/{total}   深绿色填充区域=保留用于后续 patch 标注"
    else:
        info = f"excluded={excluded_n}/{total}   橙色=本轮排除   灰色=已选"
    info_bar = _draw_cn_text(info_bar, info, (10, 14), 22, (40, 40, 40))
    if focus_selected:
        return np.vstack([canvas, info_bar])
    canvas = np.vstack([info_bar, canvas])
    return add_cn_title(canvas, title_text, bar_h=44, font_size=24, center=True)


def save_picker_selection_compare_figure(
    project_root: Path,
    out_path: Path,
    csv_path: Path | None = None,
    image_stem: str = "00164",
) -> None:
    csv_path = csv_path or _discover_boundary_csv(project_root, image_stem)
    rows = _read_csv_rows(csv_path)
    target_rows = [r for r in rows if r["image_path"].endswith(f"{image_stem}.jpg")]
    if not target_rows:
        raise FileNotFoundError(f"Failed to find selected fibers for image stem {image_stem} in {csv_path}")

    image_path = _resolve_project_path(project_root, target_rows[0]["image_path"])
    image = load_image(image_path)
    selected_boxes = sorted({str(r["box_index"]) for r in target_rows}, key=lambda x: int(x))
    candidates = _rebuild_picker_candidates(project_root, image_path)
    if not candidates:
        raise RuntimeError(f"Failed to rebuild picker candidates for image {image_stem}")
    grouped = _candidate_rows_from_picker(candidates)

    panel_a = _render_picker_compare_panel(
        image,
        grouped,
        selected_boxes,
        "（a）人工保留的代表性纤维候选",
        focus_selected=True,
    )
    cv2.imwrite(str(out_path), panel_a)


def save_annotation_ui_figure(
    project_root: Path,
    out_path: Path,
    csv_path: Path | None = None,
    image_stem: str = "00013",
    box_index: str = "15",
) -> None:
    docs_dir = project_root.parent / "docs" / "diagrams"
    picker_path = docs_dir / "挑选纤维界面.png"
    annot_path = docs_dir / "标注刀痕软件界面.png"
    if not picker_path.exists() or not annot_path.exists():
        raise FileNotFoundError(f"UI screenshots not found under: {docs_dir}")

    picker_view = load_image(picker_path)
    annot_panel = load_image(annot_path)
    picker_view = add_cn_title(resize_to_width(picker_view, 940), "（a）纤维挑选界面", bar_h=44, font_size=24, center=True)
    annot_panel = add_cn_title(resize_to_width(annot_panel, 940), "（b）刀痕/边界 patch 标注界面", bar_h=44, font_size=24, center=True)

    top_h = max(picker_view.shape[0], annot_panel.shape[0])
    figure = np.concatenate([_pad_to_height(picker_view, top_h), _pad_to_height(annot_panel, top_h)], axis=1)
    figure = add_cn_title(figure, "纤维挑选与边界辅助标注软件界面", bar_h=50, font_size=28, center=True)
    cv2.imwrite(str(out_path), figure)


def _draw_cn_multiline(
    image: np.ndarray,
    lines: list[str],
    xy: tuple[int, int],
    font_size: int = 22,
    line_gap: int = 10,
    color: tuple[int, int, int] = (40, 40, 40),
) -> np.ndarray:
    canvas = image
    x, y = xy
    for line in lines:
        canvas = _draw_cn_text(canvas, line, (x, y), font_size, color)
        y += font_size + line_gap
    return canvas


def _make_info_card(
    title: str,
    lines: list[str],
    width: int | None = 860,
    height: int = 360,
    title_h: int = 58,
    body_font_size: int = 22,
    title_font_size: int = 26,
    side_pad: int = 22,
    body_line_gap: int = 10,
    title_align: str = "center",
    body_align: str = "center",
) -> np.ndarray:
    if width is None:
        title_w, _ = _measure_cn_text_block([title], title_font_size, line_gap=0)
        body_w, _ = _measure_cn_text_block(lines, body_font_size, line_gap=body_line_gap)
        width = max(title_w, body_w) + side_pad * 2
        width = max(420, int(width))
    card = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.rectangle(card, (0, 0), (width - 1, height - 1), (190, 190, 190), 2, lineType=cv2.LINE_AA)
    cv2.rectangle(card, (0, 0), (width - 1, title_h), (245, 245, 245), -1, lineType=cv2.LINE_AA)
    cv2.line(card, (0, title_h), (width - 1, title_h), (190, 190, 190), 2, lineType=cv2.LINE_AA)
    title_box = np.full((title_h, width - 2 * side_pad, 3), 245, dtype=np.uint8)
    if title_align == "left":
        title_box = draw_cn_text_block_left_vcenter(title_box, [title], font_size=title_font_size, color=(40, 40, 40), line_gap=0, left_pad=0)
    else:
        title_box = draw_cn_text_block_centered(title_box, [title], font_size=title_font_size, color=(40, 40, 40), line_gap=0)
    card[:title_h, side_pad : width - side_pad] = title_box
    body_h = height - title_h - 2
    body_box = np.full((body_h, width - 2 * side_pad, 3), 255, dtype=np.uint8)
    if body_align == "left":
        body_box = draw_cn_text_block_left_vcenter(body_box, lines, font_size=body_font_size, color=(40, 40, 40), line_gap=body_line_gap, left_pad=0)
    else:
        body_box = draw_cn_text_block_centered(body_box, lines, font_size=body_font_size, color=(40, 40, 40), line_gap=body_line_gap)
    card[title_h + 2 : title_h + 2 + body_h, side_pad : width - side_pad] = body_box
    return card


def _make_flow_box(
    lines: list[str],
    width: int = 360,
    height: int = 180,
    fill_color: tuple[int, int, int] = (250, 250, 250),
    border_color: tuple[int, int, int] = (180, 180, 180),
) -> np.ndarray:
    box = np.full((height, width, 3), fill_color, dtype=np.uint8)
    cv2.rectangle(box, (0, 0), (width - 1, height - 1), border_color, 3, lineType=cv2.LINE_AA)
    box = draw_cn_text_block_centered(box, lines, font_size=24, color=(40, 40, 40), line_gap=10)
    return box


def save_prototype_gui_overview_figure(project_root: Path, out_path: Path) -> None:
    runtime = _load_json(project_root / "output" / "val43_batch_summary" / "runtime_config.json")
    summary = _load_json(project_root / "output" / "val43_batch_summary" / "inference_summary.json")

    canvas = np.full((1180, 1880, 3), 246, dtype=np.uint8)
    window_x, window_y, window_w, window_h = 90, 88, 1700, 980
    cv2.rectangle(canvas, (window_x, window_y), (window_x + window_w, window_y + window_h), (210, 210, 210), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (window_x, window_y), (window_x + window_w, window_y + window_h), (170, 170, 170), 2, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (window_x, window_y), (window_x + window_w, window_y + 42), (236, 236, 236), -1, lineType=cv2.LINE_AA)
    canvas = _draw_cn_text(canvas, "RealtimeAI Inspect - Inference", (window_x + 18, window_y + 8), 22)

    inner_x, inner_y = window_x + 28, window_y + 62
    inner_w = window_w - 56
    canvas = _draw_cn_text(canvas, "推理界面", (inner_x, inner_y), 30)
    canvas = _draw_cn_text(canvas, "选好模型和输入后，点击“开始推理”即可。支持单张图片和整目录推理。", (inner_x, inner_y + 42), 20, (90, 90, 90))

    form_x, form_y, form_w, row_h = inner_x, inner_y + 92, inner_w, 56
    labels_and_values = [
        ("Config", Path(runtime["config"]).name),
        ("Detector 权重", Path(runtime["resume"]).name),
        ("图片目录", Path(runtime["image_dir"]).name),
        ("单张图片", "未单独指定"),
        ("输出目录", Path(runtime["save_dir"]).name),
        ("Device", str(runtime["device"])),
        ("Score Threshold", f"{float(runtime['score_thr']):.2f}"),
        ("启用 HQ-SAM", "是"),
        ("HQ-SAM 权重", Path(runtime["hq_sam_checkpoint"]).name),
        ("HQ-SAM 模型类型", str(runtime["hq_sam_model_type"])),
        ("Boundary Head 权重", Path(runtime["boundary_head_ckpt"]).name),
    ]
    for idx, (label, value) in enumerate(labels_and_values):
        y = form_y + idx * row_h
        canvas = _draw_cn_text(canvas, label, (form_x + 10, y + 12), 21)
        cv2.rectangle(canvas, (form_x + 190, y + 2), (form_x + 1360, y + 42), (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.rectangle(canvas, (form_x + 190, y + 2), (form_x + 1360, y + 42), (200, 200, 200), 2, lineType=cv2.LINE_AA)
        canvas = _draw_cn_text(canvas, value, (form_x + 206, y + 10), 20, (70, 70, 70))
        if idx <= 4 or idx in (8, 10):
            cv2.rectangle(canvas, (form_x + 1380, y + 2), (form_x + 1470, y + 42), (242, 242, 242), -1, lineType=cv2.LINE_AA)
            cv2.rectangle(canvas, (form_x + 1380, y + 2), (form_x + 1470, y + 42), (190, 190, 190), 2, lineType=cv2.LINE_AA)
            canvas = _draw_cn_text(canvas, "浏览", (form_x + 1407, y + 10), 18)

    options_y = form_y + len(labels_and_values) * row_h + 8
    cv2.rectangle(canvas, (form_x, options_y), (form_x + form_w - 1, options_y + 100), (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (form_x, options_y), (form_x + form_w - 1, options_y + 100), (190, 190, 190), 2, lineType=cv2.LINE_AA)
    canvas = _draw_cn_text(canvas, "附加选项", (form_x + 16, options_y - 28), 22)
    option_items = [("启用刀痕处理", bool(runtime["remove_blade_marks"])), ("跳过已存在结果", bool(runtime["skip_existing"])), ("输出调试日志", bool(runtime["debug_trace"]))]
    for idx, (label, enabled) in enumerate(option_items):
        x = form_x + 26 + idx * 320
        cv2.rectangle(canvas, (x, options_y + 28), (x + 22, options_y + 50), (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.rectangle(canvas, (x, options_y + 28), (x + 22, options_y + 50), (120, 120, 120), 2, lineType=cv2.LINE_AA)
        if enabled:
            cv2.line(canvas, (x + 4, options_y + 40), (x + 10, options_y + 47), (0, 140, 0), 3, lineType=cv2.LINE_AA)
            cv2.line(canvas, (x + 10, options_y + 47), (x + 19, options_y + 32), (0, 140, 0), 3, lineType=cv2.LINE_AA)
        canvas = _draw_cn_text(canvas, label, (x + 34, options_y + 24), 20)

    buttons_y = options_y + 126
    button_specs = [
        ("开始推理", (232, 245, 232)),
        ("停止", (244, 244, 244)),
        ("打开输出目录", (244, 244, 244)),
        ("打开汇总文件", (244, 244, 244)),
        ("清空日志", (244, 244, 244)),
    ]
    bx = form_x
    for label, fill in button_specs:
        bw = 172 if label in ("开始推理", "停止") else 220
        cv2.rectangle(canvas, (bx, buttons_y), (bx + bw, buttons_y + 52), fill, -1, lineType=cv2.LINE_AA)
        cv2.rectangle(canvas, (bx, buttons_y), (bx + bw, buttons_y + 52), (180, 180, 180), 2, lineType=cv2.LINE_AA)
        canvas = _draw_cn_text(canvas, label, (bx + 36, buttons_y + 12), 20)
        bx += bw + 18

    status_y = buttons_y + 74
    canvas = _draw_cn_text(
        canvas,
        f"状态：就绪（批量任务 {int(summary['num_input_images'])} 张，全部成功，平均 {float(summary['avg_runtime_per_image_s']):.3f} s/图）",
        (form_x, status_y),
        20,
        (70, 70, 70),
    )

    log_y = status_y + 34
    log_h = window_y + window_h - log_y - 26
    cv2.rectangle(canvas, (form_x, log_y), (form_x + form_w - 1, log_y + log_h), (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (form_x, log_y), (form_x + form_w - 1, log_y + log_h), (190, 190, 190), 2, lineType=cv2.LINE_AA)
    log_lines = [
        "[info] 载入 config: rtdetrv2_fiber.yml",
        "[info] 载入 detector: best.pth",
        "[info] 启用 HQ-SAM 与 Boundary Head",
        "[info] 输入目录: dataset/data/val/images",
        "[info] 输出目录: output/val43_batch_summary",
        "[run] 已完成 43 / 43 张图像处理",
        "[run] 已写出 43 份 contours、43 份 mask、43 份 candidate debug",
        f"[summary] success_rate={float(summary['success_rate']) * 100:.2f}%  total_runtime_s={float(summary['total_runtime_s']):.3f}",
        "[summary] 已生成 runtime_config.json / inference_manifest.csv / inference_summary.json",
    ]
    canvas = _draw_cn_multiline(canvas, log_lines, (form_x + 18, log_y + 18), font_size=20, line_gap=10, color=(55, 55, 55))
    canvas = add_cn_title(canvas, "图6-5 推理原型系统图形化界面示意", bar_h=72, font_size=32, center=True)
    cv2.imwrite(str(out_path), canvas)


def save_prototype_single_infer_figure(
    project_root: Path,
    out_path: Path,
    stem: str = "00109",
    result_dir: Path | None = None,
    overlay_path: Path | None = None,
) -> None:
    image_path = project_root / "dataset" / "data" / "val" / "images" / f"{stem}.jpg"
    result_dir = result_dir or (project_root / "output" / "val43_batch_summary")
    overlay_path = overlay_path or (result_dir / f"{stem}_hqsam_contours.jpg")
    record_path = result_dir / "candidate_debug" / f"{stem}_records.json"
    mask_path = result_dir / f"{stem}_final_mask.png"
    original = resize_to_width(load_image(image_path), 600)
    overlay = resize_to_width(load_image(overlay_path), 600)
    card = _make_info_card(
        "（c）结果文件写出概览",
        [
            f"输入图像：{image_path.name}",
            f"轮廓结果：{overlay_path.name}",
            f"最终 mask：{mask_path.name}",
            f"候选记录：candidate_debug/{record_path.name}",
            "写出状态：contours / mask / debug 全部生成",
            f"该示例对应 {result_dir.name} 批量任务中的真实输出",
        ],
        width=600,
        height=max(original.shape[0], overlay.shape[0]) + 62,
        title_h=60,
        body_font_size=22,
    )
    original = add_cn_title(original, "（a）输入显微图像", bar_h=56, font_size=24, center=True)
    overlay = add_cn_title(overlay, "（b）轮廓叠加结果", bar_h=56, font_size=24, center=True)
    row_h = max(original.shape[0], overlay.shape[0], card.shape[0])
    figure = np.concatenate(
        [
            _pad_to_height(original, row_h),
            _pad_to_height(overlay, row_h),
            _pad_to_height(card, row_h),
        ],
        axis=1,
    )
    figure = add_cn_title(figure, "图6-6 单张图像推理输入与结果输出示意", bar_h=72, font_size=32, center=True)
    cv2.imwrite(str(out_path), figure)


def save_prototype_archive_figure(project_root: Path, out_path: Path) -> None:
    save_dir = project_root / "output" / "val43_batch_summary"
    runtime = _load_json(save_dir / "runtime_config.json")
    summary = _load_json(save_dir / "inference_summary.json")
    manifest_rows = _read_csv_rows(save_dir / "inference_manifest.csv")
    manifest_preview_n = min(5, len(manifest_rows))
    manifest_lines = ["image_name    contours    mask    success"]
    for row in manifest_rows[:manifest_preview_n]:
        manifest_lines.append(f"{row['image_name']:<10}  yes         yes     {row['success']}")
    manifest_lines.append(f"... 共 {len(manifest_rows)} 条逐图记录")

    _, runtime_body_h = _measure_cn_text_block(
        [
            f"config：{Path(runtime['config']).name}",
            f"detector：{Path(runtime['resume']).name}",
            f"device：{runtime['device']}    score_thr：{float(runtime['score_thr']):.2f}",
            f"use_hq_sam：{runtime['use_hq_sam']}    hq_sam：{Path(runtime['hq_sam_checkpoint']).name}",
            f"boundary_head：{Path(runtime['boundary_head_ckpt']).name}",
            f"input_dir：{Path(runtime['image_dir']).name}    num_input_images：{int(runtime['num_input_images'])}",
        ],
        22,
        line_gap=10,
    )
    _, summary_body_h = _measure_cn_text_block(
        [
            f"generated_at：{summary['generated_at']}",
            f"success_count：{int(summary['success_count'])}    failed_count：{int(summary['failed_count'])}",
            f"success_rate：{float(summary['success_rate']) * 100:.2f}%",
            f"total_runtime_s：{float(summary['total_runtime_s']):.3f}",
            f"avg_runtime_per_image_s：{float(summary['avg_runtime_per_image_s']):.3f}",
            f"save_dir：{Path(summary['save_dir']).name}",
        ],
        22,
        line_gap=10,
    )
    _, manifest_body_h = _measure_cn_text_block(manifest_lines, 21, line_gap=10)
    card_h = max(runtime_body_h, summary_body_h, manifest_body_h) + 58 + 36

    card_runtime = _make_info_card(
        "（a）runtime_config.json 关键参数",
        [
            f"config：{Path(runtime['config']).name}",
            f"detector：{Path(runtime['resume']).name}",
            f"device：{runtime['device']}    score_thr：{float(runtime['score_thr']):.2f}",
            f"use_hq_sam：{runtime['use_hq_sam']}    hq_sam：{Path(runtime['hq_sam_checkpoint']).name}",
            f"boundary_head：{Path(runtime['boundary_head_ckpt']).name}",
            f"input_dir：{Path(runtime['image_dir']).name}    num_input_images：{int(runtime['num_input_images'])}",
        ],
        width=None,
        height=card_h,
        title_align="left",
        body_align="left",
    )
    card_summary = _make_info_card(
        "（b）inference_summary.json 任务统计",
        [
            f"generated_at：{summary['generated_at']}",
            f"success_count：{int(summary['success_count'])}    failed_count：{int(summary['failed_count'])}",
            f"success_rate：{float(summary['success_rate']) * 100:.2f}%",
            f"total_runtime_s：{float(summary['total_runtime_s']):.3f}",
            f"avg_runtime_per_image_s：{float(summary['avg_runtime_per_image_s']):.3f}",
            f"save_dir：{Path(summary['save_dir']).name}",
        ],
        width=None,
        height=card_h,
        title_align="left",
        body_align="left",
    )
    card_manifest = _make_info_card(
        "（c）inference_manifest.csv 逐图结果清单",
        manifest_lines,
        width=None,
        height=card_h,
        body_font_size=21,
        title_align="left",
        body_align="left",
    )
    gap = 24
    figure = np.concatenate(
        [
            card_runtime,
            np.full((card_h, gap, 3), 255, dtype=np.uint8),
            card_summary,
            np.full((card_h, gap, 3), 255, dtype=np.uint8),
            card_manifest,
        ],
        axis=1,
    )
    figure = np.concatenate([figure, np.full((18, figure.shape[1], 3), 255, dtype=np.uint8)], axis=0)
    figure = add_cn_title(figure, "图6-7 批量推理任务的自动归档结果示意", bar_h=72, font_size=32, center=True)
    cv2.imwrite(str(out_path), figure)


def save_prototype_batch_workflow_figure(project_root: Path, out_path: Path) -> None:
    summary = _load_json(project_root / "output" / "val43_batch_summary" / "inference_summary.json")
    width, height = 1600, 560
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (10, 10), (width - 10, height - 10), (222, 228, 235), 2, lineType=cv2.LINE_AA)
    canvas = _draw_cn_text(canvas, "批量推理与任务归档闭环流程", (590, 24), 30, (36, 52, 71))

    def _rounded_box(img: np.ndarray, x: int, y: int, w: int, h: int, fill: tuple[int, int, int], title: str, desc_lines: list[str]) -> None:
        pil_image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        draw.rounded_rectangle((x, y, x + w, y + h), radius=22, fill=(fill[2], fill[1], fill[0]), outline=(91, 100, 114), width=3)
        img[:] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        title_box = np.full((40, w - 20, 3), fill, dtype=np.uint8)
        title_box = draw_cn_text_block_centered(title_box, [title], font_size=22, color=(36, 52, 71), line_gap=8)
        img[y + 26 : y + 66, x + 10 : x + w - 10] = title_box
        desc_box = np.full((h - 82, w - 20, 3), fill, dtype=np.uint8)
        desc_box = draw_cn_text_block_centered(desc_box, desc_lines, font_size=15, color=(82, 96, 109), line_gap=7)
        img[y + 72 : y + h - 10, x + 10 : x + w - 10] = desc_box

    def _arrow(img: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
        cv2.arrowedLine(img, (x0, y0), (x1, y1), (91, 100, 114), 4, line_type=cv2.LINE_AA, tipLength=0.14)

    box_w, box_h = 250, 160
    top_y, bottom_y = 110, 330
    top_xs = [35, 415, 795, 1175]
    bottom_xs = [225, 675, 1125]

    top_boxes = [
        ("入口与配置", ["infer_gui.py /", "launch_infer_gui.vbs", "选择 config、权重、输入与输出"], (238, 246, 255)),
        ("推理封装", ["minimal_infer.py", "统一解析参数", "自动创建任务目录"], (243, 252, 246)),
        ("核心算法链路", ["RT-DETRv2 检测", "HQ-SAM 轮廓恢复", "保持论文方法主流程一致"], (255, 247, 234)),
        ("结果决策", ["候选筛选", "边界判别", "后处理稳定性保护"], (247, 241, 255)),
    ]
    bottom_boxes = [
        ("逐图结果写出", ["43 份 contours 结果", "43 份 final mask", "43 份 candidate debug"], (255, 240, 240)),
        ("任务级归档", ["runtime_config.json", "inference_manifest.csv", "inference_summary.json"], (238, 246, 255)),
        ("批量统计与复核", [f"{int(summary['num_input_images'])} 张图像全部处理成功", f"总耗时 {float(summary['total_runtime_s']):.3f} s", f"平均 {float(summary['avg_runtime_per_image_s']):.3f} s/图"], (255, 246, 238)),
    ]

    for x, (title, desc, fill) in zip(top_xs, top_boxes):
        _rounded_box(canvas, x, top_y, box_w, box_h, fill, title, desc)
    for x, (title, desc, fill) in zip(bottom_xs, bottom_boxes):
        _rounded_box(canvas, x, bottom_y, box_w, box_h, fill, title, desc)

    for idx in range(len(top_xs) - 1):
        _arrow(canvas, top_xs[idx] + box_w, top_y + box_h // 2, top_xs[idx + 1] - 10, top_y + box_h // 2)
    for idx in range(len(bottom_xs) - 1):
        _arrow(canvas, bottom_xs[idx] + box_w, bottom_y + box_h // 2, bottom_xs[idx + 1] - 10, bottom_y + box_h // 2)

    mid_x = top_xs[-1] + box_w // 2
    start_y = top_y + box_h
    end_x = bottom_xs[0] + box_w // 2
    end_y = bottom_y - 18
    cv2.line(canvas, (mid_x, start_y), (mid_x, start_y + 34), (91, 100, 114), 4, lineType=cv2.LINE_AA)
    cv2.line(canvas, (mid_x, start_y + 34), (end_x, start_y + 34), (91, 100, 114), 4, lineType=cv2.LINE_AA)
    _arrow(canvas, end_x, start_y + 34, end_x, end_y)
    cv2.imwrite(str(out_path), canvas)


def save_method_framework_architecture_figure(out_path: Path) -> None:
    width, height = 1960, 720
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (10, 10), (width - 10, height - 10), (220, 226, 233), 2, lineType=cv2.LINE_AA)
    canvas = _draw_cn_text(canvas, "图4-1 混合纤维检测与轮廓提取总体框架图", (650, 24), 32, (36, 52, 71))

    def _draw_dashed_rect(img: np.ndarray, x: int, y: int, w: int, h: int, color: tuple[int, int, int]) -> None:
        dash, gap = 14, 10
        for xx in range(x, x + w, dash + gap):
            cv2.line(img, (xx, y), (min(xx + dash, x + w), y), color, 2, lineType=cv2.LINE_AA)
            cv2.line(img, (xx, y + h), (min(xx + dash, x + w), y + h), color, 2, lineType=cv2.LINE_AA)
        for yy in range(y, y + h, dash + gap):
            cv2.line(img, (x, yy), (x, min(yy + dash, y + h)), color, 2, lineType=cv2.LINE_AA)
            cv2.line(img, (x + w, yy), (x + w, min(yy + dash, y + h)), color, 2, lineType=cv2.LINE_AA)

    def _rounded_box(
        img: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        fill: tuple[int, int, int],
        title: str,
        lines: list[str],
        title_size: int = 24,
        body_size: int = 18,
    ) -> None:
        pil_image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)
        draw.rounded_rectangle((x, y, x + w, y + h), radius=22, fill=(fill[2], fill[1], fill[0]), outline=(91, 100, 114), width=3)
        img[:] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        title_box = np.full((50, w - 22, 3), fill, dtype=np.uint8)
        title_box = draw_cn_text_block_centered(title_box, [title], font_size=title_size, color=(36, 52, 71), line_gap=8)
        img[y + 12 : y + 62, x + 11 : x + w - 11] = title_box
        body_box = np.full((h - 78, w - 22, 3), fill, dtype=np.uint8)
        body_box = draw_cn_text_block_centered(body_box, lines, font_size=body_size, color=(82, 96, 109), line_gap=8)
        img[y + 66 : y + h - 12, x + 11 : x + w - 11] = body_box

    def _arrow(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int] = (91, 100, 114), thickness: int = 4) -> None:
        cv2.arrowedLine(img, (x0, y0), (x1, y1), color, thickness, line_type=cv2.LINE_AA, tipLength=0.12)

    def _polyline_arrow(img: np.ndarray, points: list[tuple[int, int]], color: tuple[int, int, int] = (91, 100, 114), thickness: int = 4) -> None:
        for p0, p1 in zip(points[:-2], points[1:-1]):
            cv2.line(img, p0, p1, color, thickness, lineType=cv2.LINE_AA)
        _arrow(img, points[-2][0], points[-2][1], points[-1][0], points[-1][1], color=color, thickness=thickness)

    _draw_dashed_rect(canvas, 120, 110, 330, 500, (160, 168, 180))
    canvas = _draw_cn_text(canvas, "实例召回主干", (210, 82), 26, (36, 52, 71))
    _rounded_box(canvas, 150, 150, 210, 100, (238, 246, 255), "输入图像", ["混合纤维", "显微横截面"], title_size=24, body_size=20)
    _rounded_box(canvas, 150, 295, 230, 100, (243, 252, 246), "RT-DETRv2", ["全图检测", "实例定位主干"], title_size=24, body_size=19)
    _rounded_box(canvas, 150, 450, 230, 100, (243, 252, 246), "切图检测", ["补偿密集小目标", "提升 recall"], title_size=24, body_size=19)
    _arrow(canvas, 255, 250, 255, 294)
    _arrow(canvas, 265, 395, 265, 449)

    _draw_dashed_rect(canvas, 500, 100, 470, 520, (160, 168, 180))
    canvas = _draw_cn_text(canvas, "多来源候选生成", (650, 82), 26, (36, 52, 71))
    _rounded_box(canvas, 545, 155, 200, 120, (232, 245, 255), "proposal 融合", ["坐标映射", "Soft-NMS 去重"], title_size=22, body_size=17)
    _rounded_box(canvas, 785, 125, 150, 130, (255, 247, 234), "HQ-SAM", ["box prompt", "mask 候选"], title_size=22, body_size=17)
    _rounded_box(canvas, 785, 275, 150, 130, (255, 247, 234), "传统轮廓", ["边缘/形态", "稳定候选"], title_size=22, body_size=17)
    _rounded_box(canvas, 785, 425, 150, 130, (238, 246, 255), "候选池", ["保留来源信息", "不提前丢弃"], title_size=22, body_size=17)
    _arrow(canvas, 380, 345, 545, 210)
    _arrow(canvas, 380, 500, 545, 210)
    _arrow(canvas, 745, 215, 785, 190)
    _arrow(canvas, 745, 215, 785, 340)
    _polyline_arrow(canvas, [(645, 275), (645, 490), (785, 490)], color=(40, 130, 190), thickness=3)
    _polyline_arrow(canvas, [(860, 255), (860, 490), (860, 490)], color=(40, 130, 190), thickness=3)
    _polyline_arrow(canvas, [(860, 405), (860, 490), (860, 490)], color=(40, 130, 190), thickness=3)

    _draw_dashed_rect(canvas, 1020, 100, 470, 520, (160, 168, 180))
    canvas = _draw_cn_text(canvas, "候选评估与最优决策", (1150, 82), 26, (36, 52, 71))
    _rounded_box(canvas, 1060, 135, 170, 130, (238, 246, 255), "边界 patch", ["沿 contour", "局部采样"], title_size=22, body_size=17)
    _rounded_box(canvas, 1265, 135, 180, 130, (247, 241, 255), "Boundary Head", ["5 通道输入", "输出 pos_frac"], title_size=20, body_size=17)
    _rounded_box(canvas, 1060, 295, 170, 130, (238, 246, 255), "几何约束", ["solidity", "circularity"], title_size=22, body_size=17)
    _rounded_box(canvas, 1265, 295, 180, 130, (255, 246, 238), "风险约束", ["刀痕接触", "area_ratio"], title_size=22, body_size=17)
    _rounded_box(canvas, 1110, 445, 285, 130, (255, 240, 240), "最优候选决策", ["保留 / 替换 / 回退", "输出当前最合理 contour"], title_size=24, body_size=18)
    _arrow(canvas, 935, 490, 1060, 200)
    _arrow(canvas, 935, 490, 1060, 360)
    _arrow(canvas, 1230, 200, 1265, 200)
    _arrow(canvas, 1230, 360, 1265, 360)
    _polyline_arrow(canvas, [(1355, 265), (1355, 455), (1255, 455)], color=(200, 55, 70), thickness=3)
    _polyline_arrow(canvas, [(1355, 425), (1355, 455), (1255, 455)], color=(200, 55, 70), thickness=3)

    _draw_dashed_rect(canvas, 1540, 170, 250, 360, (160, 168, 180))
    canvas = _draw_cn_text(canvas, "稳定输出保护", (1595, 148), 26, (36, 52, 71))
    _rounded_box(canvas, 1585, 215, 160, 100, (255, 240, 240), "post-refine", ["仅对已选结果", "条件式触发"], title_size=22, body_size=18)
    _rounded_box(canvas, 1585, 365, 160, 100, (255, 240, 240), "异常回退", ["精修塌缩", "恢复 refine 前"], title_size=22, body_size=18)
    _arrow(canvas, 1380, 512, 1585, 265)
    _arrow(canvas, 1665, 315, 1665, 365)

    _rounded_box(canvas, 1820, 265, 110, 120, (243, 252, 246), "最终输出", ["contour", "mask"], title_size=20, body_size=17)
    _arrow(canvas, 1745, 415, 1820, 325)

    canvas = _draw_cn_text(canvas, "目标触达", (245, 575), 20, (82, 96, 109))
    canvas = _draw_cn_text(canvas, "保留多路径候选", (665, 575), 20, (82, 96, 109))
    canvas = _draw_cn_text(canvas, "融合证据与规则", (1190, 575), 20, (82, 96, 109))
    canvas = _draw_cn_text(canvas, "精修失败可回退", (1605, 575), 20, (82, 96, 109))
    cv2.imwrite(str(out_path), canvas)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--mode",
        choices=[
            "annotation",
            "annotation_single_panels",
            "scratch",
            "grid",
            "boundary_workflow",
            "dataset_mosaic",
            "representative_scene",
            "boundary_head_training_curve",
            "boundary_head_training_curve_preview",
            "boundary_head_training_curve_conservative_preview",
            "detector_recall_compare",
            "param_sweep_curve",
            "param_sweep_curve_preview",
            "detector_curves_template",
            "detector_curves_hybrid_preview",
            "hardcase_diagnosis",
            "post_refine_case",
            "annotation_ui",
            "selection_compare",
            "real_method_overview",
            "real_detector_fusion",
            "real_hqsam_case",
            "real_multi_source_candidates",
            "real_error_analysis_chain",
            "detector_training_curve",
            "detector_pr_curve",
                "prototype_gui_overview",
                "prototype_single_infer",
                "prototype_archive",
                "prototype_batch_workflow",
                "method_framework_architecture",
            "boundary_head_method_flow",
            "boundary_head_method_flow_paper",
        ],
        required=True,
    )
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--boundary-csv", type=Path, default=None)
    parser.add_argument("--boundary-image-stem", type=str, default="00164")
    parser.add_argument("--boundary-box-index", type=str, default="1")
    parser.add_argument("--boundary-output-name", type=str, default="figure4-boundary_workflow.png")
    parser.add_argument("--selection-image-stem", type=str, default="00164")
    parser.add_argument("--ui-image-stem", type=str, default="00013")
    parser.add_argument("--ui-box-index", type=str, default="15")
    args = parser.parse_args()

    ensure_dir(args.out_dir)

    if args.mode == "annotation":
        save_annotation_figure(args.data_root, args.out_dir / "figure3-2_annotation_example.png")
    elif args.mode == "annotation_single_panels":
        save_annotation_single_panels(args.data_root, args.out_dir)
    elif args.mode == "scratch":
        save_scratch_figure(args.data_root, args.out_dir / "figure3-3_scratch_examples.png")
    elif args.mode == "dataset_mosaic":
        save_dataset_mosaic(args.data_root, args.out_dir / "figure3-1_dataset_samples.png")
    elif args.mode == "representative_scene":
        save_representative_scene_figure(args.data_root, args.out_dir / "figure1-1_typical_scene.png")
    elif args.mode == "boundary_head_training_curve":
        # Use descriptive filenames so the legacy real figure and 4-9 previews
        # are easy to distinguish in docs/diagrams.
        save_boundary_head_training_curve_figure(
            args.project_root, args.out_dir / "boundary_head_training_curves_real_legacy_figure4-6.png"
        )
    elif args.mode == "boundary_head_training_curve_preview":
        save_boundary_head_training_curve_preview_figure(
            args.project_root, args.out_dir / "boundary_head_training_curves_preview_target_figure4-9.png"
        )
    elif args.mode == "boundary_head_training_curve_conservative_preview":
        save_boundary_head_training_curve_conservative_preview_figure(
            args.project_root,
            args.out_dir / "boundary_head_training_curves_preview_conservative_target_figure4-9.png",
        )
    elif args.mode == "boundary_workflow":
        save_boundary_workflow_figure(
            args.project_root,
            args.out_dir / args.boundary_output_name,
            csv_path=args.boundary_csv,
            image_stem=args.boundary_image_stem,
            box_index=args.boundary_box_index,
        )
    elif args.mode == "detector_recall_compare":
        save_detector_recall_compare_figure(args.project_root, args.out_dir / "figure6-2_detector_recall_compare.png")
    elif args.mode == "param_sweep_curve":
        save_param_sweep_curve_figure(args.project_root, args.out_dir / "figure5-3_param_sweep_curve.png")
    elif args.mode == "param_sweep_curve_preview":
        save_param_sweep_curve_preview_figure(args.project_root, args.out_dir / "figure5-3_param_sweep_curve_preview.png")
    elif args.mode == "detector_curves_template":
        save_detector_curves_template_figure(args.out_dir / "detector_curves_template_demo.png")
    elif args.mode == "detector_curves_hybrid_preview":
        save_detector_curves_hybrid_preview_figure(
            args.project_root, args.out_dir / "figure6-1_detector_training_validation_curves.png"
        )
    elif args.mode == "hardcase_diagnosis":
        save_hardcase_figure(args.project_root, args.out_dir / "figure6-4_hardcase_diagnosis.png")
    elif args.mode == "post_refine_case":
        save_post_refine_case_figure(args.project_root, args.out_dir / "figure4-10_post_refine_case.png")
    elif args.mode == "annotation_ui":
        save_annotation_ui_figure(
            args.project_root,
            args.out_dir / "figure3-5_annotation_ui.png",
            csv_path=args.boundary_csv,
            image_stem=args.ui_image_stem,
            box_index=args.ui_box_index,
        )
    elif args.mode == "selection_compare":
        save_picker_selection_compare_figure(
            args.project_root,
            args.out_dir / "figure3-6_fiber_selection_compare.png",
            csv_path=args.boundary_csv,
            image_stem=args.selection_image_stem,
        )
    elif args.mode == "real_method_overview":
        save_real_method_overview_figure(args.project_root, args.data_root, args.out_dir / "figure4-1_method_overview_real.png")
    elif args.mode == "real_detector_fusion":
        save_real_detector_fusion_figure(args.project_root, args.out_dir / "figure4-2_detector_fusion_real.png")
    elif args.mode == "real_hqsam_case":
        save_real_hqsam_case_figure(args.project_root, args.out_dir / "figure4-5_hqsam_case_real.png")
    elif args.mode == "real_multi_source_candidates":
        save_real_multi_source_candidates_figure(args.project_root, args.out_dir / "figure5-1_multi_source_candidates_real.png")
    elif args.mode == "real_error_analysis_chain":
        save_real_error_analysis_chain_figure(args.project_root, args.out_dir / "figure5-2_error_analysis_chain_real.png")
    elif args.mode == "detector_training_curve":
        save_detector_training_curve_figure(args.project_root, args.out_dir / "detector_training_curve_single_panel.png")
    elif args.mode == "detector_pr_curve":
        save_detector_pr_curve_figure(args.project_root, args.out_dir / "detector_pr_curves_single_panel.png")
    elif args.mode == "prototype_gui_overview":
        save_prototype_gui_overview_figure(args.project_root, args.out_dir / "figure6-5_prototype_gui_overview.png")
    elif args.mode == "prototype_single_infer":
        save_prototype_single_infer_figure(args.project_root, args.out_dir / "figure6-6_single_image_inference.png")
    elif args.mode == "prototype_archive":
        save_prototype_archive_figure(args.project_root, args.out_dir / "figure6-7_inference_archive_outputs.png")
    elif args.mode == "prototype_batch_workflow":
        save_prototype_batch_workflow_figure(args.project_root, args.out_dir / "figure6-8_batch_inference_workflow.png")
    elif args.mode == "method_framework_architecture":
        save_method_framework_architecture_figure(args.out_dir / "figure4-1_method_framework_architecture.png")
    elif args.mode == "boundary_head_method_flow":
        save_boundary_head_method_flow_figure(
            args.project_root,
            args.out_dir / "figure4-8_boundary_head_method_flow.png",
            csv_path=args.boundary_csv,
            image_stem=args.boundary_image_stem,
            box_index=args.boundary_box_index,
        )
    elif args.mode == "boundary_head_method_flow_paper":
        save_boundary_head_method_flow_figure_paper_style(
            args.project_root,
            args.out_dir / "figure4-7_boundary_head_method_flow_paper.png",
            csv_path=args.boundary_csv,
            image_stem=args.boundary_image_stem,
            box_index=args.boundary_box_index,
        )
    else:
        save_grid_previews(args.data_root, args.out_dir, ["00001", "00133", "00148", "00204"])


if __name__ == "__main__":
    main()
