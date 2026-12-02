import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def read_rows(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"csv not found: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        headers = reader.fieldnames or []
    return headers, rows


def write_rows(csv_path: Path, headers, rows):
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def to_int_label(v):
    try:
        return int(v)
    except Exception:
        return -1


def make_fiber_key(row):
    return (
        str(row.get("image_path", "")).strip(),
        str(row.get("box_index", "")).strip(),
    )


def build_fiber_stats(rows):
    stats = {}
    for row in rows:
        if not is_valid_annotation_row(row):
            continue
        key = make_fiber_key(row)
        item = stats.setdefault(
            key,
            {"total": 0, "labeled": 0, "unlabeled": 0, "pos": 0, "neg": 0},
        )
        item["total"] += 1
        label = to_int_label(row.get("label", -1))
        if label == 1:
            item["labeled"] += 1
            item["pos"] += 1
        elif label == 0:
            item["labeled"] += 1
            item["neg"] += 1
        else:
            item["unlabeled"] += 1
    return stats


def update_fiber_stats_item(stats, row, old_label, new_label):
    key = make_fiber_key(row)
    item = stats.get(key)
    if item is None or old_label == new_label:
        return

    if old_label == 1:
        item["labeled"] = max(0, item["labeled"] - 1)
        item["pos"] = max(0, item["pos"] - 1)
    elif old_label == 0:
        item["labeled"] = max(0, item["labeled"] - 1)
        item["neg"] = max(0, item["neg"] - 1)
    else:
        item["unlabeled"] = max(0, item["unlabeled"] - 1)

    if new_label == 1:
        item["labeled"] += 1
        item["pos"] += 1
    elif new_label == 0:
        item["labeled"] += 1
        item["neg"] += 1
    else:
        item["unlabeled"] += 1


def format_fiber_status(row, fiber_stats):
    item = fiber_stats.get(make_fiber_key(row))
    if item is None or item["total"] <= 0:
        return "fiber_status=unknown"

    labeled = int(item["labeled"])
    unlabeled = int(item["unlabeled"])
    if labeled == 0:
        state = "unseen"
    elif unlabeled == 0:
        state = "done"
    else:
        state = "partial"
    return f"fiber_status={state}"


def is_valid_annotation_row(row):
    patch_path = str(row.get("patch_path", "")).strip()
    image_path = str(row.get("image_path", "")).strip()
    if patch_path == "" or image_path == "":
        return False
    try:
        float(row.get("x", ""))
        float(row.get("y", ""))
    except Exception:
        return False
    return True


def resolve_path(raw_path: str, csv_path: Path, workspace_root: Path):
    p = Path(raw_path)
    candidates = [p, csv_path.parent / p, workspace_root / p]
    for c in candidates:
        if c.exists():
            return c.resolve()
    return candidates[1].resolve()


def load_patch_bundle(npz_path: Path):
    if not npz_path.exists():
        return (
            np.zeros((256, 256, 3), dtype=np.uint8),
            np.zeros((64, 64), dtype=np.uint8),
            np.zeros((64, 64), dtype=np.uint8),
        )
    data = np.load(npz_path)["patch"].astype(np.float32)
    if data.ndim != 3 or data.shape[0] < 3:
        return (
            np.zeros((256, 256, 3), dtype=np.uint8),
            np.zeros((64, 64), dtype=np.uint8),
            np.zeros((64, 64), dtype=np.uint8),
        )
    rgb = data[:3].transpose(1, 2, 0)
    rgb = np.clip(rgb, 0.0, 1.0)
    rgb = (rgb * 255.0).astype(np.uint8)
    hq_mask = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8)
    trad_mask = np.zeros((rgb.shape[0], rgb.shape[1]), dtype=np.uint8)
    if data.shape[0] >= 4:
        hq_mask = (data[3] > 0.5).astype(np.uint8)
    if data.shape[0] >= 5:
        trad_mask = (data[4] > 0.5).astype(np.uint8)
    return rgb, hq_mask, trad_mask


def fit_height(image: np.ndarray, target_h: int):
    h, w = image.shape[:2]
    if h == target_h:
        return image
    scale = target_h / float(h)
    new_w = max(1, int(w * scale))
    return cv2.resize(image, (new_w, target_h), interpolation=cv2.INTER_AREA)


def fit_to_box(image: np.ndarray, max_w: int, max_h: int):
    h, w = image.shape[:2]
    scale = min(max_w / float(w), max_h / float(h), 1.0)
    if scale >= 1.0:
        return image, 1.0
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA), scale


def pad_to_width(image: np.ndarray, target_w: int):
    h, w = image.shape[:2]
    if w >= target_w:
        return image
    canvas = np.zeros((h, target_w, 3), dtype=image.dtype)
    x0 = (target_w - w) // 2
    canvas[:, x0:x0 + w] = image
    return canvas


def render_pannable_square_view(
    image_bgr: np.ndarray,
    center_x: int,
    center_y: int,
    window_size: int,
    output_size: int,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
):
    h, w = image_bgr.shape[:2]
    window_size = max(32, int(window_size))
    output_size = max(32, int(output_size))
    half = window_size / 2.0
    cx = float(center_x) + float(pan_x)
    cy = float(center_y) + float(pan_y)
    if w > 0:
        cx = min(max(cx, half), max(half, w - half))
    if h > 0:
        cy = min(max(cy, half), max(half, h - half))
    x0 = int(round(cx - half))
    y0 = int(round(cy - half))
    x1 = x0 + window_size
    y1 = y0 + window_size

    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(w, x1)
    src_y1 = min(h, y1)
    crop = np.zeros((window_size, window_size, 3), dtype=image_bgr.dtype)
    if src_x1 > src_x0 and src_y1 > src_y0:
        dst_x0 = src_x0 - x0
        dst_y0 = src_y0 - y0
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        crop[dst_y0:dst_y1, dst_x0:dst_x1] = image_bgr[src_y0:src_y1, src_x0:src_x1]
    view = cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_NEAREST)
    meta = {
        "window_size": float(window_size),
        "output_size": float(output_size),
        "pan_x": float(cx - float(center_x)),
        "pan_y": float(cy - float(center_y)),
    }
    return view, meta


def find_contour_image_path(image_path: Path, contour_dir: Path | None, workspace_root: Path, cache: dict):
    key = str(image_path.resolve())
    if key in cache:
        return cache[key]
    stem = image_path.stem
    candidate_names = [
        f"{stem}_hqsam_contours.jpg",
        f"{stem}_hqsam_contours.png",
        f"{stem}_hqsam_contours.jpeg",
    ]
    search_dirs = []
    if contour_dir is not None and contour_dir.exists():
        search_dirs.append(contour_dir)
        contours_subdir = contour_dir / "contours"
        if contours_subdir.exists():
            search_dirs.append(contours_subdir)
    default_dir = workspace_root / "RtDETRv2" / "output" / "rtdetrv2_fiber_4" / "cross_pick_v2_v3_area_to_ref" / "contours"
    if default_dir.exists():
        search_dirs.append(default_dir)
    default_root = workspace_root / "RtDETRv2" / "output" / "rtdetrv2_fiber_4" / "cross_pick_v2_v3_area_to_ref"
    if default_root.exists():
        search_dirs.append(default_root)
    for base in search_dirs:
        for name in candidate_names:
            p = base / name
            if p.exists():
                cache[key] = p.resolve()
                return cache[key]
    output_root = workspace_root / "RtDETRv2" / "output" / "rtdetrv2_fiber_4"
    if output_root.exists():
        for name in candidate_names:
            hits = list(output_root.rglob(name))
            if hits:
                cache[key] = hits[0].resolve()
                return cache[key]
    cache[key] = None
    return None


def load_contour_bgr(image_path: Path, contour_dir: Path | None, workspace_root: Path, cache: dict):
    contour_path = find_contour_image_path(image_path, contour_dir, workspace_root, cache)
    if contour_path is None:
        return None
    contour_bgr = cv2.imread(str(contour_path), cv2.IMREAD_COLOR)
    return contour_bgr


def crop_local_canvas(image_bgr: np.ndarray, x: int, y: int, local_window_size: int):
    h, w = image_bgr.shape[:2]
    half = max(1, local_window_size // 2)
    x0 = max(0, x - half)
    y0 = max(0, y - half)
    x1 = min(w, x + half)
    y1 = min(h, y + half)
    crop = image_bgr[y0:y1, x0:x1]
    if crop.size == 0:
        crop = np.zeros((local_window_size, local_window_size, 3), dtype=np.uint8)
        x0 = y0 = 0
        x1 = y1 = 0
    ch, cw = crop.shape[:2]
    canvas = np.zeros((local_window_size, local_window_size, 3), dtype=np.uint8)
    sy = max(0, (local_window_size - ch) // 2)
    sx = max(0, (local_window_size - cw) // 2)
    canvas[sy:sy + ch, sx:sx + cw] = crop
    return canvas, (x0, y0, x1, y1), (sx, sy)


def crop_local_view(image_bgr: np.ndarray, x: int, y: int, local_window_size: int, local_zoom_size: int):
    crop, _, _ = crop_local_canvas(image_bgr, x, y, local_window_size)
    return cv2.resize(crop, (local_zoom_size, local_zoom_size), interpolation=cv2.INTER_NEAREST)


def build_isolated_fiber_local_view(
    image_bgr: np.ndarray,
    x: int,
    y: int,
    local_window_size: int,
    local_zoom_size: int,
    hq_mask_local: np.ndarray,
    trad_mask_local: np.ndarray,
):
    local_canvas, (lx0, ly0, lx1, ly1), (offset_x, offset_y) = crop_local_canvas(image_bgr, x, y, local_window_size)
    mask_canvas = np.zeros((local_window_size, local_window_size), dtype=np.uint8)

    # 采集 patch 固定围绕当前边界点裁 64x64，这里把该局部掩膜按原图坐标放回当前左侧局部窗口。
    patch_h, patch_w = trad_mask_local.shape[:2]
    if patch_h <= 0 or patch_w <= 0:
        patch_h = patch_w = 64
    patch_half_w = max(1, patch_w // 2)
    patch_half_h = max(1, patch_h // 2)
    px0 = max(0, x - patch_half_w)
    py0 = max(0, y - patch_half_h)
    px1 = min(image_bgr.shape[1], px0 + patch_w)
    py1 = min(image_bgr.shape[0], py0 + patch_h)

    src_mask = trad_mask_local if np.any(trad_mask_local > 0) else hq_mask_local
    ix0 = max(lx0, px0)
    iy0 = max(ly0, py0)
    ix1 = min(lx1, px1)
    iy1 = min(ly1, py1)
    if ix1 > ix0 and iy1 > iy0:
        dst_x0 = offset_x + (ix0 - lx0)
        dst_y0 = offset_y + (iy0 - ly0)
        dst_x1 = dst_x0 + (ix1 - ix0)
        dst_y1 = dst_y0 + (iy1 - iy0)
        src_x0 = ix0 - px0
        src_y0 = iy0 - py0
        src_x1 = src_x0 + (ix1 - ix0)
        src_y1 = src_y0 + (iy1 - iy0)
        mask_canvas[dst_y0:dst_y1, dst_x0:dst_x1] = (src_mask[src_y0:src_y1, src_x0:src_x1] > 0).astype(np.uint8) * 255

    masked = np.zeros_like(local_canvas)
    masked[mask_canvas > 0] = local_canvas[mask_canvas > 0]
    contours, _ = cv2.findContours(mask_canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cv2.drawContours(masked, contours, -1, (0, 255, 0), 2, lineType=cv2.LINE_AA)
    cv2.circle(masked, (local_window_size // 2, local_window_size // 2), 3, (0, 255, 255), -1, lineType=cv2.LINE_AA)
    return cv2.resize(masked, (local_zoom_size, local_zoom_size), interpolation=cv2.INTER_NEAREST)


def draw_zoom_buttons(canvas: np.ndarray):
    h, w = canvas.shape[:2]
    y1 = 10
    y2 = min(50, h - 1)
    bw = 80
    gap = 10
    x_start = max(10, w - (bw * 4 + gap * 3 + 20))
    labels = [("L-", "left_minus"), ("L+", "left_plus"), ("R-", "right_minus"), ("R+", "right_plus")]
    buttons = {}
    for i, (text, key) in enumerate(labels):
        x1 = x_start + i * (bw + gap)
        x2 = x1 + bw
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (200, 200, 200), 2, lineType=cv2.LINE_AA)
        cv2.putText(canvas, text, (x1 + 22, y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (230, 230, 230), 2, cv2.LINE_AA)
        buttons[key] = (x1, y1, x2, y2)
    return buttons


def build_panel(
    row,
    row_index,
    total_rows,
    csv_path: Path,
    fiber_status_text: str,
    image_rgb: np.ndarray,
    patch_rgb: np.ndarray,
    patch_hq_mask: np.ndarray,
    patch_trad_mask: np.ndarray,
    contour_bgr: np.ndarray | None,
    max_image_h: int,
    patch_preview_size: int,
    view_max_w: int,
    view_max_h: int,
    left_view: str,
    right_view: str,
    local_window_size: int,
    local_zoom_size: int,
    left_less_zoom_times: float,
    left_top_zoom_mult: float,
    left_bottom_zoom_mult: float,
    right_zoom_mult: float,
    left_top_pan_x: float,
    left_top_pan_y: float,
    left_bottom_pan_x: float,
    left_bottom_pan_y: float,
):
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    patch_bgr = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2BGR)

    x = int(float(row["x"]))
    y = int(float(row["y"]))
    cv2.circle(image_bgr, (x, y), 22, (0, 0, 255), 3, lineType=cv2.LINE_AA)
    cv2.circle(image_bgr, (x, y), 3, (0, 255, 255), -1, lineType=cv2.LINE_AA)
    right_window_size = max(1, int(local_window_size / max(1e-6, right_zoom_mult)))
    local_bgr = crop_local_view(image_bgr, x, y, right_window_size, local_zoom_size)
    left_zoom_mult = float(left_bottom_zoom_mult)
    left_bottom_window_size = max(1, int(local_window_size * max(1.0, left_less_zoom_times) / max(1e-6, left_zoom_mult)))
    available_h = max(520, int(view_max_h) - 130)
    left_panel_size = max(260, min(560, int(available_h // 2)))
    left_top_size = left_panel_size
    left_bottom_size = left_panel_size
    left_column_w = left_panel_size

    left_bottom_bgr, left_bottom_meta = render_pannable_square_view(
        image_bgr,
        x,
        y,
        left_bottom_window_size,
        left_bottom_size,
        pan_x=left_bottom_pan_x,
        pan_y=left_bottom_pan_y,
    )

    if contour_bgr is not None:
        contour_view_src = contour_bgr.copy()
        cv2.circle(contour_view_src, (x, y), 18, (0, 0, 255), 2, lineType=cv2.LINE_AA)
        cv2.circle(contour_view_src, (x, y), 3, (0, 255, 255), -1, lineType=cv2.LINE_AA)
        left_top_window_size = left_bottom_window_size
        left_top_bgr, left_top_meta = render_pannable_square_view(
            contour_view_src,
            x,
            y,
            left_top_window_size,
            left_top_size,
            pan_x=left_top_pan_x,
            pan_y=left_top_pan_y,
        )
        top_title = "Contour view"
    else:
        manual_view_src = image_bgr.copy()
        cv2.circle(manual_view_src, (x, y), 18, (0, 0, 255), 2, lineType=cv2.LINE_AA)
        cv2.circle(manual_view_src, (x, y), 3, (0, 255, 255), -1, lineType=cv2.LINE_AA)
        left_top_window_size = max(left_bottom_window_size, max(image_bgr.shape[0], image_bgr.shape[1]) // 2)
        left_top_bgr, left_top_meta = render_pannable_square_view(
            manual_view_src,
            x,
            y,
            left_top_window_size,
            left_top_size,
            pan_x=left_top_pan_x,
            pan_y=left_top_pan_y,
        )
        top_title = "Manual search view"

    left_top_bgr = pad_to_width(left_top_bgr, left_column_w)
    left_bottom_bgr = pad_to_width(left_bottom_bgr, left_column_w)
    left_stack = np.vstack([left_top_bgr, left_bottom_bgr])
    cv2.putText(left_stack, top_title, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (80, 255, 120), 2, cv2.LINE_AA)
    cv2.putText(left_stack, "Current left view", (16, left_top_bgr.shape[0] + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 220, 120), 2, cv2.LINE_AA)

    if right_view == "local":
        right_bgr = local_bgr
    else:
        right_bgr = cv2.resize(patch_bgr, (patch_preview_size, patch_preview_size), interpolation=cv2.INTER_AREA)
    right_bgr = fit_height(right_bgr, left_stack.shape[0])

    canvas = np.hstack([left_stack, right_bgr])
    bar_h = 160
    bar = np.full((bar_h, canvas.shape[1], 3), 20, dtype=np.uint8)
    canvas = np.vstack([bar, canvas])
    pane_rects = {
        "left_top": (0, bar_h, left_column_w, bar_h + left_top_bgr.shape[0]),
        "left_bottom": (0, bar_h + left_top_bgr.shape[0], left_column_w, bar_h + left_top_bgr.shape[0] + left_bottom_bgr.shape[0]),
    }

    info_1 = f"{csv_path.name}  row={row_index + 1}/{total_rows}  label={row.get('label', '-1')}"
    info_2 = f"img={Path(row['image_path']).name}  box={row['box_index']}  pt={row['point_index']}  xy=({row['x']}, {row['y']})"
    info_3 = fiber_status_text
    info_4 = "keys: [1]=good  [0]=bad  [u]=-1  [s]=skip  [b]=back  [q]=save&quit"
    info_5 = f"left_zoom={left_zoom_mult:.3f}x  right_zoom={right_zoom_mult:.3f}x"

    cv2.putText(canvas, info_1, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (230, 230, 230), 2, cv2.LINE_AA)
    cv2.putText(canvas, info_2, (16, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (210, 210, 210), 2, cv2.LINE_AA)
    cv2.putText(canvas, info_3, (16, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (120, 230, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, info_4, (16, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (180, 220, 255), 2, cv2.LINE_AA)
    info_4_x = max(700, canvas.shape[1] - 880)
    cv2.putText(canvas, info_5, (info_4_x, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (180, 255, 200), 2, cv2.LINE_AA)
    buttons = draw_zoom_buttons(canvas)

    canvas, scale = fit_to_box(canvas, view_max_w, view_max_h)
    if scale != 1.0:
        scaled = {}
        for k, (x1, y1, x2, y2) in buttons.items():
            scaled[k] = (
                int(x1 * scale),
                int(y1 * scale),
                int(x2 * scale),
                int(y2 * scale),
            )
        buttons = scaled
    pane_meta = {}
    for name, (x1, y1, x2, y2) in pane_rects.items():
        if name == "left_top":
            src_meta = left_top_meta
        else:
            src_meta = left_bottom_meta
        out_size = max(1.0, float(src_meta["output_size"]) * float(scale))
        pane_meta[name] = {
            "rect": (
                int(x1 * scale),
                int(y1 * scale),
                int(x2 * scale),
                int(y2 * scale),
            ),
            "img_per_px_x": float(src_meta["window_size"]) / out_size,
            "img_per_px_y": float(src_meta["window_size"]) / out_size,
        }
    return canvas, buttons, pane_meta


def summarize_labels(rows):
    n_pos = 0
    n_neg = 0
    n_unlabeled = 0
    for r in rows:
        l = to_int_label(r.get("label", -1))
        if l == 1:
            n_pos += 1
        elif l == 0:
            n_neg += 1
        else:
            n_unlabeled += 1

    ratio_text = "N/A"
    if n_neg > 0:
        ratio_text = f"{n_pos / n_neg:.3f}"
    elif n_pos > 0:
        ratio_text = "inf"

    if n_pos == 0 and n_neg == 0:
        advice = "还没有 0/1 标注；下次先按 1:1 目标各标一批。"
    elif n_pos == 0:
        advice = "当前只有 0 类；下次优先补 1（真实外边界）。"
    elif n_neg == 0:
        advice = "当前只有 1 类；下次优先补 0（刀痕/伪轮廓）。"
    else:
        ratio = n_pos / n_neg
        if ratio > 2.0:
            advice = "1 类偏多；下次优先补 0，重点找刀痕与内部纹理。"
        elif ratio < 0.5:
            advice = "0 类偏多；下次优先补 1，重点找稳定外轮廓。"
        else:
            advice = "比例基本均衡；下次保持当前标准继续标注。"

    return n_pos, n_neg, n_unlabeled, ratio_text, advice


def main():
    parser = argparse.ArgumentParser(description="边界patch交互标注器")
    parser.add_argument("--csv-path", type=str, required=True)
    parser.add_argument("--workspace-root", type=str, default=".")
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--autosave-every", type=int, default=50)
    parser.add_argument("--all", action="store_true", help="标注所有行；默认只看label=-1")
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument("--window-name", type=str, default="Boundary Patch Annotator")
    parser.add_argument("--max-image-height", type=int, default=700)
    parser.add_argument("--patch-preview-size", type=int, default=320)
    parser.add_argument("--view-max-width", type=int, default=1600)
    parser.add_argument("--view-max-height", type=int, default=900)
    parser.add_argument("--left-view", type=str, choices=["full", "local"], default="local")
    parser.add_argument("--right-view", type=str, choices=["patch", "local"], default="local")
    parser.add_argument("--local-window-size", type=int, default=220)
    parser.add_argument("--local-zoom-size", type=int, default=1000)
    parser.add_argument("--left-less-zoom-times", type=float, default=5.0)
    parser.add_argument("--contour-dir", type=str, default="", help="可选：对应 *_hqsam_contours.jpg 所在目录，用于左上轮廓视图。")
    parser.add_argument("--state-path", type=str, default="")
    parser.add_argument("--disable-auto-resume", action="store_true")
    args = parser.parse_args()

    csv_path = Path(args.csv_path).resolve()
    workspace_root = Path(args.workspace_root).resolve()
    contour_dir = Path(args.contour_dir).resolve() if args.contour_dir else None
    contour_cache = {}
    headers, rows = read_rows(csv_path)
    state_path = Path(args.state_path).resolve() if args.state_path else (csv_path.parent / "annotate_state.json")
    resume_row = None
    if not args.disable_auto_resume and state_path.exists():
        try:
            with state_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("next_row"), int):
                resume_row = data["next_row"]
        except Exception:
            resume_row = None

    def save_state(next_row: int):
        if args.disable_auto_resume:
            return
        row = max(0, min(len(rows), int(next_row)))
        with state_path.open("w", encoding="utf-8") as f:
            json.dump({"next_row": row}, f, ensure_ascii=False)

    required = {"patch_path", "image_path", "x", "y", "label", "box_index", "point_index"}
    missing = required.difference(set(headers))
    if missing:
        raise RuntimeError(f"csv缺少字段: {sorted(missing)}")

    if not args.no_backup:
        bak_path = csv_path.with_name(csv_path.name + ".bak")
        if not bak_path.exists():
            shutil.copy2(csv_path, bak_path)

    invalid_rows = [i for i, row in enumerate(rows) if not is_valid_annotation_row(row)]
    if invalid_rows:
        print(f"warning: 跳过 {len(invalid_rows)} 条损坏记录，例如第 {invalid_rows[0] + 2} 行。")
    fiber_stats = build_fiber_stats(rows)

    only_unlabeled = not args.all
    targets = []
    for i, row in enumerate(rows):
        if not is_valid_annotation_row(row):
            continue
        if only_unlabeled:
            if to_int_label(row.get("label", -1)) == -1:
                targets.append(i)
        else:
            targets.append(i)
    if not targets:
        print("没有可标注的行。")
        save_state(len(rows))
        n_pos, n_neg, n_unlabeled, ratio_text, advice = summarize_labels(rows)
        print(f"saved: {csv_path}")
        print(f"label_counts: {{1: {n_pos}, 0: {n_neg}, -1: {n_unlabeled}}}")
        print(f"ratio_1_to_0: {ratio_text}")
        print(f"next_focus: {advice}")
        return

    pos = 0
    effective_start_row = args.start_row if args.start_row > 0 else (resume_row if resume_row is not None else 0)
    if effective_start_row > 0:
        found = None
        for j, idx in enumerate(targets):
            if idx >= effective_start_row:
                found = j
                break
        if found is not None:
            pos = found
    if pos < len(targets):
        save_state(targets[pos])

    zoom_step = 2.5
    ui_state = {
        "buttons": {},
        "pane_meta": {},
        "pending_action": None,
        "left_top_zoom_mult": 4.3,
        "left_bottom_zoom_mult": 4.3,
        "right_zoom_mult": 1.0,
        "left_top_pan_x": 0.0,
        "left_top_pan_y": 0.0,
        "left_bottom_pan_x": 0.0,
        "left_bottom_pan_y": 0.0,
        "dragging_pane": None,
        "r_down": False,
        "last_x": 0,
        "last_y": 0,
    }

    def on_mouse(event, x, y, flags, param):
        if hasattr(cv2, "EVENT_MOUSEWHEEL") and event in (
            cv2.EVENT_MOUSEWHEEL,
            getattr(cv2, "EVENT_MOUSEHWHEEL", -99999),
        ):
            get_delta = getattr(cv2, "getMouseWheelDelta", None)
            if get_delta is not None:
                delta = int(get_delta(flags))
            else:
                delta = int((int(flags) >> 16) & 0xFFFF)
                if delta & 0x8000:
                    delta -= 0x10000
            if delta == 0:
                return
            for pane_name, meta in param.get("pane_meta", {}).items():
                x1, y1, x2, y2 = meta["rect"]
                if x1 <= x <= x2 and y1 <= y <= y2:
                    factor = 1.2 if delta > 0 else (1.0 / 1.2)
                    if pane_name in ("left_top", "left_bottom"):
                        new_zoom = min(64.0, max(1.0 / (zoom_step ** 8), float(param["left_bottom_zoom_mult"]) * factor))
                        param["left_top_zoom_mult"] = new_zoom
                        param["left_bottom_zoom_mult"] = new_zoom
                    return
        if event == cv2.EVENT_LBUTTONDOWN:
            for action, (x1, y1, x2, y2) in param["buttons"].items():
                if x1 <= x <= x2 and y1 <= y <= y2:
                    param["pending_action"] = action
                    return
            return
        if event == cv2.EVENT_RBUTTONDOWN:
            param["r_down"] = True
            param["last_x"] = x
            param["last_y"] = y
            param["dragging_pane"] = None
            for pane_name, meta in param.get("pane_meta", {}).items():
                x1, y1, x2, y2 = meta["rect"]
                if x1 <= x <= x2 and y1 <= y <= y2:
                    param["dragging_pane"] = pane_name
                    break
            return
        if event == cv2.EVENT_MOUSEMOVE and param.get("r_down") and param.get("dragging_pane"):
            pane_name = param["dragging_pane"]
            meta = param["pane_meta"].get(pane_name)
            if meta is None:
                return
            dx = x - param["last_x"]
            dy = y - param["last_y"]
            scale_x = float(meta["img_per_px_x"])
            scale_y = float(meta["img_per_px_y"])
            if pane_name == "left_top":
                param["left_top_pan_x"] -= float(dx) * scale_x
                param["left_top_pan_y"] -= float(dy) * scale_y
            elif pane_name == "left_bottom":
                param["left_bottom_pan_x"] -= float(dx) * scale_x
                param["left_bottom_pan_y"] -= float(dy) * scale_y
            param["last_x"] = x
            param["last_y"] = y
            return
        if event == cv2.EVENT_RBUTTONUP:
            param["r_down"] = False
            param["dragging_pane"] = None
            return

    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(args.window_name, on_mouse, ui_state)

    changed = 0
    while 0 <= pos < len(targets):
        row_idx = targets[pos]
        row = rows[row_idx]
        if not is_valid_annotation_row(row):
            pos += 1
            save_state(targets[pos] if pos < len(targets) else len(rows))
            continue
        ui_state["left_top_pan_x"] = 0.0
        ui_state["left_top_pan_y"] = 0.0
        ui_state["left_bottom_pan_x"] = 0.0
        ui_state["left_bottom_pan_y"] = 0.0
        ui_state["left_top_zoom_mult"] = ui_state["left_bottom_zoom_mult"]

        img_path = resolve_path(row["image_path"], csv_path, workspace_root)
        patch_path = resolve_path(row["patch_path"], csv_path, workspace_root)

        if img_path.exists():
            image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                image_rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
            else:
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = np.zeros((720, 1280, 3), dtype=np.uint8)

        patch_rgb, patch_hq_mask, patch_trad_mask = load_patch_bundle(patch_path)
        contour_bgr = load_contour_bgr(img_path, contour_dir, workspace_root, contour_cache)
        while True:
            fiber_status_text = format_fiber_status(row, fiber_stats)
            panel, buttons, pane_meta = build_panel(
                row,
                row_idx,
                len(rows),
                csv_path,
                fiber_status_text,
                image_rgb,
                patch_rgb,
                patch_hq_mask,
                patch_trad_mask,
                contour_bgr,
                max_image_h=args.max_image_height,
                patch_preview_size=args.patch_preview_size,
                view_max_w=args.view_max_width,
                view_max_h=args.view_max_height,
                left_view=args.left_view,
                right_view=args.right_view,
                local_window_size=args.local_window_size,
                local_zoom_size=args.local_zoom_size,
                left_less_zoom_times=args.left_less_zoom_times,
                left_top_zoom_mult=ui_state["left_top_zoom_mult"],
                left_bottom_zoom_mult=ui_state["left_bottom_zoom_mult"],
                right_zoom_mult=ui_state["right_zoom_mult"],
                left_top_pan_x=ui_state["left_top_pan_x"],
                left_top_pan_y=ui_state["left_top_pan_y"],
                left_bottom_pan_x=ui_state["left_bottom_pan_x"],
                left_bottom_pan_y=ui_state["left_bottom_pan_y"],
            )
            ui_state["buttons"] = buttons
            ui_state["pane_meta"] = pane_meta
            cv2.imshow(args.window_name, panel)
            key = cv2.waitKeyEx(30)

            action = ui_state["pending_action"]
            ui_state["pending_action"] = None
            if action == "left_plus":
                ui_state["left_bottom_zoom_mult"] *= zoom_step
                ui_state["left_top_zoom_mult"] = ui_state["left_bottom_zoom_mult"]
                continue
            if action == "left_minus":
                ui_state["left_bottom_zoom_mult"] = max(1.0 / (zoom_step ** 6), ui_state["left_bottom_zoom_mult"] / zoom_step)
                ui_state["left_top_zoom_mult"] = ui_state["left_bottom_zoom_mult"]
                continue
            if action == "right_plus":
                ui_state["right_zoom_mult"] *= zoom_step
                continue
            if action == "right_minus":
                ui_state["right_zoom_mult"] = max(1.0 / (zoom_step ** 6), ui_state["right_zoom_mult"] / zoom_step)
                continue

            if key in (ord("1"), ord("0"), ord("u")):
                new_label = 1 if key == ord("1") else 0 if key == ord("0") else -1
                old_label = to_int_label(row.get("label", -1))
                if old_label != new_label:
                    rows[row_idx]["label"] = str(new_label)
                    update_fiber_stats_item(fiber_stats, row, old_label, new_label)
                    changed += 1
                pos += 1
                save_state(targets[pos] if pos < len(targets) else len(rows))
                if changed >= max(1, args.autosave_every):
                    write_rows(csv_path, headers, rows)
                    changed = 0
                break
            if key == ord("s"):
                pos += 1
                save_state(targets[pos] if pos < len(targets) else len(rows))
                break
            if key == ord("b"):
                pos = max(0, pos - 1)
                save_state(targets[pos] if pos < len(targets) else len(rows))
                break
            if key in (ord("q"), 27):
                save_state(row_idx)
                pos = len(targets)
                break

    if changed > 0:
        write_rows(csv_path, headers, rows)
    cv2.destroyAllWindows()

    n_pos, n_neg, n_unlabeled, ratio_text, advice = summarize_labels(rows)
    print(f"saved: {csv_path}")
    print(f"label_counts: {{1: {n_pos}, 0: {n_neg}, -1: {n_unlabeled}}}")
    print(f"ratio_1_to_0: {ratio_text}")
    print(f"next_focus: {advice}")


if __name__ == "__main__":
    main()
