from datetime import datetime
from pathlib import Path

import cv2


def emit_trace(enabled, log_path, msg):
    if not enabled:
        return
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if log_path:
        with Path(log_path).open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def resolve_path(raw_path, field_name, project_root, allow_missing=False):
    p = Path(raw_path).expanduser()
    candidates = [p]
    if not p.is_absolute():
        candidates.append(Path(project_root) / p)
        candidates.append(Path.cwd() / p)
    seen = set()
    ordered = []
    for c in candidates:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(c)
    for c in ordered:
        if c.exists():
            return c.resolve()
    if allow_missing:
        return ordered[0].resolve()
    tried = ", ".join(str(c.resolve()) for c in ordered)
    raise FileNotFoundError(f"{field_name} not found: {raw_path}. tried: {tried}")


def list_images(image_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_dir = Path(image_dir).resolve()
    if not image_dir.exists():
        raise FileNotFoundError(f"image_dir not found: {image_dir}")
    return sorted([p for p in image_dir.rglob("*") if p.suffix.lower() in exts])


def opencv_preprocess(
    image_np,
    clahe_clip=2.0,
    clahe_grid=8,
    bilateral_d=5,
    bilateral_sigma=35,
    sharpen=0.2,
    trace_enabled=False,
    trace_log_path=None,
):
    emit_trace(
        trace_enabled,
        trace_log_path,
        f"opencv_preprocess:start shape={tuple(image_np.shape)} dtype={image_np.dtype}",
    )
    bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(clahe_clip),
        tileGridSize=(int(clahe_grid), int(clahe_grid)),
    )
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    bgr2 = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    bgr3 = cv2.bilateralFilter(
        bgr2,
        int(bilateral_d),
        float(bilateral_sigma),
        float(bilateral_sigma),
    )
    if sharpen > 0:
        blur = cv2.GaussianBlur(bgr3, (0, 0), 1.0)
        bgr3 = cv2.addWeighted(
            bgr3,
            1.0 + float(sharpen),
            blur,
            -float(sharpen),
            0,
        )
    out = cv2.cvtColor(bgr3, cv2.COLOR_BGR2RGB)
    emit_trace(trace_enabled, trace_log_path, f"opencv_preprocess:done shape={tuple(out.shape)}")
    return out
