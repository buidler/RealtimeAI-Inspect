import numpy as np
import torch
import torchvision.transforms as T


def box_iou(box_a, box_b):
    ax0, ay0, ax1, ay1 = [float(v) for v in box_a]
    bx0, by0, bx1, by1 = [float(v) for v in box_b]
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = max(1e-6, area_a + area_b - inter)
    return float(inter / union)


def soft_nms_gaussian(boxes_np, scores_np, sigma=0.5, score_thr=0.2):
    boxes = boxes_np.astype(np.float32).copy()
    scores = scores_np.astype(np.float32).copy()
    idxs = np.arange(len(scores))
    kept = []
    kept_scores = []
    while len(scores) > 0:
        top_idx = int(np.argmax(scores))
        top_box = boxes[top_idx]
        top_score = float(scores[top_idx])
        top_orig_idx = int(idxs[top_idx])
        if top_score < float(score_thr):
            break
        kept.append(top_orig_idx)
        kept_scores.append(top_score)
        ious = np.array([box_iou(top_box, box) for box in boxes], dtype=np.float32)
        scores = scores * np.exp(-(ious * ious) / max(1e-6, float(sigma)))
        boxes = np.delete(boxes, top_idx, axis=0)
        scores = np.delete(scores, top_idx, axis=0)
        idxs = np.delete(idxs, top_idx, axis=0)
    return kept, kept_scores


def run_detector_raw(model, image_pil, device, resize_hw=(640, 640)):
    resize_h, resize_w = [int(v) for v in resize_hw]
    transforms = T.Compose([T.Resize((resize_h, resize_w)), T.ToTensor()])
    w, h = image_pil.size
    im_data = transforms(image_pil)[None].to(device)
    orig_size = torch.tensor([w, h])[None].to(device)
    with torch.no_grad():
        _, boxes, scores = model(im_data, orig_size)
    raw_scores = scores[0].detach().cpu().numpy().astype(np.float32)
    raw_boxes = boxes[0].detach().cpu().numpy().astype(np.float32)
    return raw_boxes, raw_scores


def filter_boxes_with_soft_nms(boxes_np, scores_np, score_thr, soft_nms_sigma, soft_nms_score_thr):
    boxes = boxes_np.astype(np.float32)
    scores = scores_np.astype(np.float32)
    keep0 = scores > float(score_thr)
    boxes = boxes[keep0]
    scores = scores[keep0]
    if boxes.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    keep_ids, keep_scores = soft_nms_gaussian(
        boxes,
        scores,
        sigma=float(soft_nms_sigma),
        score_thr=float(soft_nms_score_thr),
    )
    if len(keep_ids) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return boxes[keep_ids], np.asarray(keep_scores, dtype=np.float32)


def run_detector_boxes_with_scores(
    model,
    image_pil,
    device,
    score_thr,
    soft_nms_sigma,
    soft_nms_score_thr,
    resize_hw=(640, 640),
):
    raw_boxes, raw_scores = run_detector_raw(
        model=model,
        image_pil=image_pil,
        device=device,
        resize_hw=resize_hw,
    )
    return filter_boxes_with_soft_nms(
        boxes_np=raw_boxes,
        scores_np=raw_scores,
        score_thr=score_thr,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_score_thr=soft_nms_score_thr,
    )


def run_detector_boxes(
    model,
    image_pil,
    device,
    score_thr,
    soft_nms_sigma,
    soft_nms_score_thr,
    resize_hw=(640, 640),
):
    boxes, _ = run_detector_boxes_with_scores(
        model=model,
        image_pil=image_pil,
        device=device,
        score_thr=score_thr,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_score_thr=soft_nms_score_thr,
        resize_hw=resize_hw,
    )
    return boxes


def iter_tiles(image_size, tile_size, tile_stride):
    width, height = [int(v) for v in image_size]
    tile_size = max(64, int(tile_size))
    tile_stride = max(16, int(tile_stride))
    if tile_size >= width and tile_size >= height:
        yield 0, 0, width, height
        return

    x_starts = list(range(0, max(1, width - tile_size + 1), tile_stride))
    y_starts = list(range(0, max(1, height - tile_size + 1), tile_stride))
    if not x_starts:
        x_starts = [0]
    if not y_starts:
        y_starts = [0]
    if x_starts[-1] != max(0, width - tile_size):
        x_starts.append(max(0, width - tile_size))
    if y_starts[-1] != max(0, height - tile_size):
        y_starts.append(max(0, height - tile_size))

    seen = set()
    for y0 in y_starts:
        for x0 in x_starts:
            x1 = min(width, x0 + tile_size)
            y1 = min(height, y0 + tile_size)
            key = (x0, y0, x1, y1)
            if key in seen:
                continue
            seen.add(key)
            yield key


def run_detector_boxes_tiled_with_scores(
    model,
    image_pil,
    device,
    score_thr,
    soft_nms_sigma,
    soft_nms_score_thr,
    tile_size,
    tile_stride,
    resize_hw=(640, 640),
    min_box_side=2.0,
):
    width, height = image_pil.size
    all_boxes = []
    all_scores = []
    for x0, y0, x1, y1 in iter_tiles((width, height), tile_size=tile_size, tile_stride=tile_stride):
        tile = image_pil.crop((x0, y0, x1, y1))
        tile_boxes, tile_scores = run_detector_raw(
            model=model,
            image_pil=tile,
            device=device,
            resize_hw=resize_hw,
        )
        if tile_boxes.shape[0] == 0:
            continue
        tile_boxes = tile_boxes.copy()
        tile_boxes[:, [0, 2]] += float(x0)
        tile_boxes[:, [1, 3]] += float(y0)
        tile_boxes[:, 0] = np.clip(tile_boxes[:, 0], 0.0, float(width))
        tile_boxes[:, 2] = np.clip(tile_boxes[:, 2], 0.0, float(width))
        tile_boxes[:, 1] = np.clip(tile_boxes[:, 1], 0.0, float(height))
        tile_boxes[:, 3] = np.clip(tile_boxes[:, 3], 0.0, float(height))
        keep = (
            (tile_boxes[:, 2] - tile_boxes[:, 0] >= float(min_box_side))
            & (tile_boxes[:, 3] - tile_boxes[:, 1] >= float(min_box_side))
        )
        tile_boxes = tile_boxes[keep]
        tile_scores = tile_scores[keep]
        if tile_boxes.shape[0] == 0:
            continue
        all_boxes.append(tile_boxes)
        all_scores.append(tile_scores)

    if not all_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    merged_boxes = np.concatenate(all_boxes, axis=0)
    merged_scores = np.concatenate(all_scores, axis=0)
    return filter_boxes_with_soft_nms(
        boxes_np=merged_boxes,
        scores_np=merged_scores,
        score_thr=score_thr,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_score_thr=soft_nms_score_thr,
    )


def run_detector_boxes_tiled(
    model,
    image_pil,
    device,
    score_thr,
    soft_nms_sigma,
    soft_nms_score_thr,
    tile_size,
    tile_stride,
    resize_hw=(640, 640),
    min_box_side=2.0,
):
    boxes, _ = run_detector_boxes_tiled_with_scores(
        model=model,
        image_pil=image_pil,
        device=device,
        score_thr=score_thr,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_score_thr=soft_nms_score_thr,
        tile_size=tile_size,
        tile_stride=tile_stride,
        resize_hw=resize_hw,
        min_box_side=min_box_side,
    )
    return boxes


def run_detector_boxes_merged_with_scores(
    model,
    image_pil,
    device,
    score_thr,
    soft_nms_sigma,
    soft_nms_score_thr,
    tile_size,
    tile_stride,
    resize_hw=(640, 640),
    min_box_side=2.0,
):
    full_boxes, full_scores = run_detector_boxes_with_scores(
        model=model,
        image_pil=image_pil,
        device=device,
        score_thr=score_thr,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_score_thr=soft_nms_score_thr,
        resize_hw=resize_hw,
    )
    tiled_boxes, tiled_scores = run_detector_boxes_tiled_with_scores(
        model=model,
        image_pil=image_pil,
        device=device,
        score_thr=score_thr,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_score_thr=soft_nms_score_thr,
        tile_size=tile_size,
        tile_stride=tile_stride,
        resize_hw=resize_hw,
        min_box_side=min_box_side,
    )
    if full_boxes.shape[0] == 0 and tiled_boxes.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    if full_boxes.shape[0] == 0:
        return tiled_boxes, tiled_scores
    if tiled_boxes.shape[0] == 0:
        return full_boxes, full_scores
    merged_boxes = np.concatenate([full_boxes, tiled_boxes], axis=0)
    merged_scores = np.concatenate([full_scores, tiled_scores], axis=0)
    return filter_boxes_with_soft_nms(
        boxes_np=merged_boxes,
        scores_np=merged_scores,
        score_thr=score_thr,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_score_thr=soft_nms_score_thr,
    )


def run_detector_boxes_merged(
    model,
    image_pil,
    device,
    score_thr,
    soft_nms_sigma,
    soft_nms_score_thr,
    tile_size,
    tile_stride,
    resize_hw=(640, 640),
    min_box_side=2.0,
):
    boxes, _ = run_detector_boxes_merged_with_scores(
        model=model,
        image_pil=image_pil,
        device=device,
        score_thr=score_thr,
        soft_nms_sigma=soft_nms_sigma,
        soft_nms_score_thr=soft_nms_score_thr,
        tile_size=tile_size,
        tile_stride=tile_stride,
        resize_hw=resize_hw,
        min_box_side=min_box_side,
    )
    return boxes
