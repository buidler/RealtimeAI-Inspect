import json
from pathlib import Path

import numpy as np


def contour_bounds(contour):
    if contour is None:
        return []
    arr = np.asarray(contour, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 3:
        return []
    x0, y0 = arr.min(axis=0)
    x1, y1 = arr.max(axis=0)
    return [float(x0), float(y0), float(x1), float(y1)]


def contour_points(contour):
    if contour is None:
        return []
    arr = np.asarray(contour, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] != 2:
        return []
    return [[float(x), float(y)] for x, y in arr.tolist()]


def save_candidate_records_json(
    candidate_records,
    image_stem,
    save_dir,
    debug_dir_name="candidate_debug",
):
    if not candidate_records:
        return None
    debug_dir = Path(save_dir) / str(debug_dir_name)
    debug_dir.mkdir(parents=True, exist_ok=True)
    summary_records = []
    for rec in candidate_records:
        summary_records.append(
            {
                "image_stem": str(image_stem),
                "box_idx": int(rec.get("box_idx", -1)),
                "box": [float(v) for v in rec.get("box", [])],
                "final_source": str(rec.get("final_source", "")),
                "final_status": str(rec.get("final_status", "")),
                "decision_note": str(rec.get("decision_note", "")),
                "soft_score": float(rec.get("soft_score", 0.0)),
                "neighbor_iou": float(rec.get("neighbor_iou", 0.0)),
                "trad_blade_overlap": float(rec.get("trad_blade_overlap", 0.0)),
                "hq_blade_overlap": float(rec.get("hq_blade_overlap", 0.0)),
                "trad_head_pos_frac": float(rec.get("trad_head_pos_frac", -1.0)),
                "hq_head_pos_frac": float(rec.get("hq_head_pos_frac", -1.0)),
                "has_blade_evidence": bool(rec.get("has_blade_evidence", False)),
                "irregular_before_refine": bool(rec.get("irregular_before_refine", False)),
                "post_refine_applied": bool(rec.get("post_refine_applied", False)),
                "post_refine_kept": bool(rec.get("post_refine_kept", False)),
                "post_refine_area_ratio": float(rec.get("post_refine_area_ratio", -1.0)),
                "trad_contour": contour_points(rec.get("trad_contour")),
                "hq_contour": contour_points(rec.get("hq_contour")),
                "final_contour": contour_points(rec.get("final_contour")),
                "trad_bounds": contour_bounds(rec.get("trad_contour")),
                "hq_bounds": contour_bounds(rec.get("hq_contour")),
                "final_bounds": contour_bounds(rec.get("final_contour")),
            }
        )
    out_path = debug_dir / f"{image_stem}_records.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "image_stem": str(image_stem),
                "record_count": len(summary_records),
                "records": summary_records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    return out_path
