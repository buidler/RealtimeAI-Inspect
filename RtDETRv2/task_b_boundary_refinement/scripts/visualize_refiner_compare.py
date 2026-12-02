from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _mask_to_bgr(mask: np.ndarray) -> np.ndarray:
    return cv2.cvtColor((mask.astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)


def _put_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
    return out


def build_compare(index_jsonl: Path, infer_dir: Path, out_path: Path, max_samples: int) -> None:
    rows = []
    count = 0
    with index_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            stem = f"{rec['image_stem']}_ann{int(rec['ann_id']):05d}"
            infer_path = infer_dir / f"{stem}_infer.jpg"
            if not infer_path.exists():
                continue
            img = cv2.imread(str(infer_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            rows.append(_put_label(img, f"{rec['image_stem']} / ann={rec['ann_id']} / src={rec.get('candidate_source', '')}"))
            count += 1
            if count >= max_samples:
                break
    if not rows:
        raise RuntimeError("no inference visualizations found to compose")
    canvas = np.concatenate(rows, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compose multiple refinement inference panels into one comparison image.")
    parser.add_argument("--index-jsonl", type=Path, required=True)
    parser.add_argument("--infer-dir", type=Path, required=True)
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_compare(args.index_jsonl, args.infer_dir, args.out_path, args.max_samples)


if __name__ == "__main__":
    main()
