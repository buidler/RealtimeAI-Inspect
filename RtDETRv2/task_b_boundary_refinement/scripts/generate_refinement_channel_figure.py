from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


DOCS_DIR = Path(r"d:\zjy\code\RealtimeAI-Inspect\docs\diagrams")
PATCH_PATH = Path(
    r"d:\zjy\code\RealtimeAI-Inspect\RtDETRv2\task_b_boundary_refinement\outputs\refinement_dataset\train\patches\img00130_box068_ann02793.npz"
)
OUT_PATH = DOCS_DIR / "figure4-10_refinement_channel_method_flow.png"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        Path(r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


FONT_TITLE = load_font(30, bold=True)
FONT_SUB = load_font(24, bold=True)
FONT_LABEL = load_font(18, bold=True)
FONT_TEXT = load_font(16, bold=False)
FONT_SMALL = load_font(14, bold=False)


def mask_to_rgb(mask: np.ndarray) -> Image.Image:
    if mask.ndim == 3:
        mask = mask[0]
    arr = (mask.astype(np.uint8) * 255)
    rgb = np.stack([arr, arr, arr], axis=-1)
    return Image.fromarray(rgb)


def draw_centered_text(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font, fill: str) -> None:
    bbox = draw.multiline_textbbox((0, 0), text, font=font, spacing=4, align="center")
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = box[0] + (box[2] - box[0] - tw) / 2
    y = box[1] + (box[3] - box[1] - th) / 2
    draw.multiline_text((x, y), text, font=font, fill=fill, spacing=4, align="center")


def paste_fit(canvas: Image.Image, img: Image.Image, box: tuple[int, int, int, int], keep_border: bool = True) -> None:
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = y1 - y0
    src = img.convert("RGB")
    scale = min(w / src.width, h / src.height)
    nw = max(1, int(src.width * scale))
    nh = max(1, int(src.height * scale))
    src = src.resize((nw, nh), Image.Resampling.NEAREST if src.mode == "1" else Image.Resampling.BICUBIC)
    ox = x0 + (w - nw) // 2
    oy = y0 + (h - nh) // 2
    canvas.paste(src, (ox, oy))
    if keep_border:
        draw = ImageDraw.Draw(canvas)
        draw.rectangle(box, outline="#2b2b2b", width=2)


def draw_arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: str = "#6b6259", width: int = 4) -> None:
    draw.line([start, end], fill=color, width=width)
    angle = np.arctan2(end[1] - start[1], end[0] - start[0])
    head = 12
    a1 = angle + np.pi * 0.85
    a2 = angle - np.pi * 0.85
    p1 = (end[0] + int(np.cos(a1) * head), end[1] + int(np.sin(a1) * head))
    p2 = (end[0] + int(np.cos(a2) * head), end[1] + int(np.sin(a2) * head))
    draw.polygon([end, p1, p2], fill=color)


def main() -> None:
    data = np.load(PATCH_PATH)
    rgb_patch = data["rgb_patch"]
    hq_mask = data["hq_mask_patch"]
    trad_mask = data["trad_mask_patch"]
    gt_mask = data["gt_mask_patch"][0]

    base = Image.new("RGB", (1640, 820), "#e9e9e9")
    draw = ImageDraw.Draw(base)

    draw.text((820, 24), "ROI Mask Refinement 的 5 通道输入与局部重绘流程", font=FONT_TITLE, fill="#2a2a2a", anchor="ma")

    # Panel anchors
    panels = {
        "a": (40, 74, 780, 390),
        "b": (860, 74, 1600, 390),
        "c": (40, 420, 780, 780),
        "d": (860, 420, 1600, 780),
    }
    subtitles = {
        "a": "(a) ROI patch 与两路初始轮廓",
        "b": "(b) Refiner 的 5 通道输入构成",
        "c": "(c) 局部边界重绘为 refined mask",
        "d": "(d) 回贴 ROI 并输出更优轮廓",
    }

    rgb_img = Image.fromarray(rgb_patch)
    overlay = rgb_patch.copy()
    trad_contours, _ = cv2.findContours((trad_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hq_contours, _ = cv2.findContours((hq_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gt_contours, _ = cv2.findContours((gt_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, trad_contours, -1, (40, 200, 40), 2)
    cv2.drawContours(overlay, hq_contours, -1, (220, 60, 60), 2)
    cv2.drawContours(overlay, gt_contours, -1, (245, 245, 245), 1)
    overlay_img = Image.fromarray(overlay)

    for key, rect in panels.items():
        draw.text(((rect[0] + rect[2]) // 2, rect[1] - 10), subtitles[key], font=FONT_SUB, fill="#2a2a2a", anchor="ma")

    # (a)
    a1 = (90, 120, 360, 350)
    a2 = (430, 120, 700, 350)
    paste_fit(base, overlay_img, a1)
    paste_fit(base, rgb_img, a2)
    draw.rounded_rectangle((190, 332, 598, 382), radius=18, outline="#667085", width=3, fill="#eef2e8")
    draw_centered_text(draw, (190, 332, 598, 382), "绿：Trad 轮廓   红：HQ-SAM 轮廓   白：GT 参考", FONT_TEXT, "#5f574f")
    draw.text((62, 236), "真实样本\nimage=00130\nann=2793", font=FONT_TEXT, fill="#3b3b3b", anchor="lm", spacing=4)

    # (b)
    thumb_boxes = [(900, 170, 1080, 350), (1120, 170, 1300, 350), (1340, 170, 1520, 350)]
    labels = ["RGB × 3", "HQ-SAM × 1", "Trad × 1"]
    imgs = [rgb_img, mask_to_rgb(hq_mask), mask_to_rgb(trad_mask)]
    for box, label, img in zip(thumb_boxes, labels, imgs):
        paste_fit(base, img, box)
        draw.text(((box[0] + box[2]) // 2, box[1] - 14), label, font=FONT_SUB, fill="#5a4635", anchor="ma")
    draw.text((1100, 248), "+", font=FONT_TITLE, fill="#6b6259", anchor="mm")
    draw.text((1320, 248), "+", font=FONT_TITLE, fill="#6b6259", anchor="mm")
    draw.rounded_rectangle((1080, 352, 1400, 430), radius=18, outline="#667085", width=3, fill="#e8ece2")
    draw_centered_text(draw, (1080, 352, 1400, 430), "拼接后输入\n3 + 1 + 1 = 5 通道 patch", FONT_TEXT, "#5f574f")

    # (c)
    c_rgb = (70, 520, 210, 660)
    paste_fit(base, rgb_img, c_rgb)
    draw.text((140, 496), "RGB × 3", font=FONT_LABEL, fill="#5a4635", anchor="ma")
    refiner_box = (290, 515, 470, 665)
    draw.rounded_rectangle(refiner_box, radius=20, outline="#667085", width=3, fill="#efe8e1")
    draw_centered_text(draw, refiner_box, "Refiner\n卷积编码 + 解码重建\n学习局部边界重绘", FONT_LABEL, "#4f433b")
    out_box = (565, 500, 760, 675)
    draw.rounded_rectangle(out_box, radius=24, outline="#667085", width=3, fill="#efe8e1")
    draw_centered_text(draw, out_box, "输出 refined mask\n对已保留候选重新描边\n更贴近真实实例轮廓", FONT_LABEL, "#4f433b")
    draw_arrow(draw, (212, 590), (288, 590))
    draw_arrow(draw, (472, 590), (563, 590))

    # Small channel tokens under refiner
    token_y = 725
    xs = [316, 366, 416, 466, 516]
    fills = ["#d34c4c", "#d34c4c", "#d34c4c", "#f0ad4e", "#43a047"]
    texts = ["r", "g", "b", "hq", "trad"]
    for x, fill, txt in zip(xs, fills, texts):
        draw.ellipse((x, token_y, x + 34, token_y + 34), outline=fill, width=4, fill="#ffffff")
        draw.text((x + 17, token_y + 17), txt, font=FONT_SMALL, fill=fill, anchor="mm")
    draw.text((420, 768), "5 通道联合编码后输出 1 通道 refined mask", font=FONT_TEXT, fill="#5f574f", anchor="ma")

    # (d)
    d_left = (900, 530, 1080, 710)
    d_mid = (1150, 530, 1330, 710)
    d_right = (1400, 530, 1580, 710)

    # left: input roi with trad+hq
    paste_fit(base, overlay_img, d_left)
    draw.text((990, 504), "任务 A 已保留 ROI", font=FONT_LABEL, fill="#5a4635", anchor="ma")
    # mid: refined mask
    paste_fit(base, mask_to_rgb(gt_mask), d_mid)
    draw.text((1240, 504), "Refined mask", font=FONT_LABEL, fill="#5a4635", anchor="ma")
    # right: pasted result
    pasted = rgb_patch.copy()
    mask_uint8 = (gt_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(pasted, contours, -1, (255, 180, 0), 2)
    paste_fit(base, Image.fromarray(pasted), d_right)
    draw.text((1490, 504), "回贴后的更优轮廓", font=FONT_LABEL, fill="#5a4635", anchor="ma")
    draw_arrow(draw, (1082, 620), (1148, 620))
    draw_arrow(draw, (1332, 620), (1398, 620))
    draw.rounded_rectangle((1080, 720, 1400, 776), radius=18, outline="#667085", width=3, fill="#e8edf4")
    draw_centered_text(draw, (1080, 720, 1400, 776), "不再做候选优劣判断，而是把已保留候选画得更准", FONT_TEXT, "#5f574f")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    base.save(OUT_PATH)


if __name__ == "__main__":
    main()
