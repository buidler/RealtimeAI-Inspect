import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from references.deploy.rtdetrv2_hqsam_infer import _select_best_hqsam_contour
from references.deploy.rtdetrv2_hqsam_infer_v2 import (  # noqa: E402
    _build_rtdetr_model,
    _build_sam,
    _list_images,
    _resolve_path,
    _soft_nms_gaussian,
)


def _boxes_after_threshold_and_softnms(model, image_pil, device, score_thr, soft_nms_sigma, soft_nms_score_thr):
    """检测框筛选：先 score-thr，再做 soft-nms，保证与现有推理口径一致。"""
    transforms = T.Compose([T.Resize((640, 640)), T.ToTensor()])
    w, h = image_pil.size
    im_data = transforms(image_pil)[None].to(device)
    orig_size = torch.tensor([w, h])[None].to(device)
    with torch.no_grad():
        _, boxes, scores = model(im_data, orig_size)

    scr = scores[0].detach().cpu().numpy().astype(np.float32)
    box = boxes[0].detach().cpu().numpy().astype(np.float32)
    keep0 = scr > float(score_thr)
    box = box[keep0]
    scr = scr[keep0]
    if box.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)

    keep_ids, _ = _soft_nms_gaussian(
        box,
        scr,
        sigma=float(soft_nms_sigma),
        score_thr=float(soft_nms_score_thr),
    )
    if len(keep_ids) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return box[keep_ids]


def _dump_single_ref_mask(model, predictor, image_path, out_path, device, score_thr, soft_nms_sigma, soft_nms_score_thr):
    """纯 HQSAM 参考掩膜：对每个检测框直接取 HQSAM 掩膜并做并集。"""
    im_pil = Image.open(image_path).convert("RGB")
    image_np = np.array(im_pil)
    h, w = image_np.shape[:2]
    mask_union = np.zeros((h, w), dtype=np.uint8)

    boxes = _boxes_after_threshold_and_softnms(
        model=model,
        image_pil=im_pil,
        device=device,
        score_thr=score_thr,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_score_thr=soft_nms_score_thr,
    )

    if boxes.shape[0] > 0:
        predictor.set_image(image_np)
        for b in boxes:
            masks, _, _ = predictor.predict(box=b, multimask_output=True)
            _, hq_mask = _select_best_hqsam_contour(masks, b, conservative_boundary=False)
            if hq_mask is None:
                continue
            mask_union[hq_mask.astype(bool)] = 255

    cv2.imwrite(str(out_path), mask_union)


def _dump_ref_mask_from_contour_image(contour_image_path, out_path):
    """兜底模式：从 *_hqsam_contours.jpg 的绿色轮廓线反推实体掩膜。"""
    im = cv2.imread(str(contour_image_path), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"cannot read contour image: {contour_image_path}")
    b, g, r = cv2.split(im)
    line = (g > 120) & (g > r + 20) & (g > b + 20)
    m = (line.astype(np.uint8) * 255)
    k = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(m.shape, dtype=np.uint8)
    for c in contours:
        if cv2.contourArea(c) < 20:
            continue
        cv2.drawContours(out, [c], -1, 255, thickness=cv2.FILLED)
    cv2.imwrite(str(out_path), out)


def main():
    parser = argparse.ArgumentParser(description="导出纯 HQSAM 参考掩膜（*_entity_mask.png）")
    parser.add_argument("-c", "--config", type=str, required=True)
    parser.add_argument("-r", "--resume", type=str, required=True)
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--score-thr", type=float, default=0.6)
    parser.add_argument("--soft-nms-sigma", type=float, default=0.5)
    parser.add_argument("--soft-nms-score-thr", type=float, default=0.16)
    parser.add_argument("--hq-sam-checkpoint", type=str, required=True)
    parser.add_argument("--hq-sam-model-type", type=str, default="vit_h")
    parser.add_argument("--expected-count", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--contour-dir", type=str, default="")
    args = parser.parse_args()

    config_path = _resolve_path(args.config, "config")
    ckpt_path = _resolve_path(args.resume, "resume")
    image_dir = _resolve_path(args.image_dir, "image_dir")
    save_dir = _resolve_path(args.save_dir, "save_dir", allow_missing=True)
    save_dir.mkdir(parents=True, exist_ok=True)

    image_paths = _list_images(image_dir)
    if not image_paths:
        raise RuntimeError("image_dir 下未找到可用图片。")
    if args.expected_count > 0 and len(image_paths) != int(args.expected_count):
        print(f"[warn] image count={len(image_paths)} != expected={args.expected_count}")

    contour_dir = None
    contour_map = {}
    if args.contour_dir:
        contour_dir = _resolve_path(args.contour_dir, "contour_dir")
        for p in contour_dir.glob("*_hqsam_contours.jpg"):
            stem = p.name.replace("_hqsam_contours.jpg", "")
            contour_map[stem] = p
        print(f"[info] contour fallback enabled, contours={len(contour_map)}")

    model = None
    predictor = None
    device = torch.device(args.device)
    if contour_dir is None:
        model = _build_rtdetr_model(config_path, ckpt_path, device)
        predictor = _build_sam(args.hq_sam_checkpoint, args.hq_sam_model_type, device)

    for i, p in enumerate(image_paths, start=1):
        out_path = save_dir / f"{p.stem}_entity_mask.png"
        if args.skip_existing and out_path.exists():
            print(f"[{i}/{len(image_paths)}] skip {out_path}")
            continue
        try:
            if contour_dir is not None:
                cpath = contour_map.get(p.stem, None)
                if cpath is None:
                    raise RuntimeError(f"missing contour image for stem={p.stem}")
                _dump_ref_mask_from_contour_image(cpath, out_path)
            else:
                _dump_single_ref_mask(
                    model=model,
                    predictor=predictor,
                    image_path=p,
                    out_path=out_path,
                    device=device,
                    score_thr=args.score_thr,
                    soft_nms_sigma=args.soft_nms_sigma,
                    soft_nms_score_thr=args.soft_nms_score_thr,
                )
            print(f"[{i}/{len(image_paths)}] saved {out_path}")
        except Exception as ex:
            # 单图失败时写空掩膜，保证全量流程不中断且文件名完整对齐。
            im = Image.open(p).convert("RGB")
            w, h = im.size
            cv2.imwrite(str(out_path), np.zeros((h, w), dtype=np.uint8))
            print(f"[{i}/{len(image_paths)}] fallback-empty {out_path} due to {ex}")

    print(f"done. save_dir={save_dir}")


if __name__ == "__main__":
    main()
