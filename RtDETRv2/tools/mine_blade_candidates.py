import argparse
import json
import re
from pathlib import Path


PANEL_RE = re.compile(r"^(?P<image_stem>.+)_box(?P<box_idx>\d+)_(?P<final_source>[^.]+)\.jpg$")
RUN_START_RE = re.compile(r"run_single:start image=(?P<image>.+)")
EVENT_RE = re.compile(r"prepare:(?P<event>[a-zA-Z0-9_]+) idx=(?P<box_idx>\d+)(?P<rest>.*)")
KV_RE = re.compile(r"([a-zA-Z0-9_]+)=([^\s]+)")


def _resolve_debug_dir(save_dir: Path) -> Path:
    candidates = [
        "blade_v4_2_debug",
        "blade_v4_1_debug",
        "blade_v4_debug",
        "blade_v3_1_debug",
        "blade_v3_debug",
        "blade_v2_debug",
    ]
    for name in candidates:
        path = save_dir / name
        if path.is_dir():
            return path
    raise FileNotFoundError(f"no blade debug dir found under {save_dir}")


def _safe_float(raw):
    try:
        return float(raw)
    except Exception:
        return raw


def _parse_key_values(text: str):
    data = {}
    for key, value in KV_RE.findall(text):
        data[key] = _safe_float(value)
    return data


def _load_panel_records(debug_dir: Path):
    records = {}
    for path in sorted(debug_dir.glob("*.jpg")):
        m = PANEL_RE.match(path.name)
        if not m:
            continue
        key = (m.group("image_stem"), int(m.group("box_idx")))
        records[key] = {
            "image_stem": m.group("image_stem"),
            "box_idx": int(m.group("box_idx")),
            "final_source": m.group("final_source"),
            "panel_path": str(path),
        }
    return records


def _load_json_records(debug_dir: Path):
    records = {}
    for path in sorted(debug_dir.glob("*_records.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for rec in payload.get("records", []):
            key = (str(rec["image_stem"]), int(rec["box_idx"]))
            records[key] = rec
    return records


def _load_log_events(log_path: Path):
    events = {}
    current_image_stem = None
    for raw_line in log_path.read_text(encoding="utf-8").splitlines():
        start_match = RUN_START_RE.search(raw_line)
        if start_match:
            current_image_stem = Path(start_match.group("image")).stem
            continue
        event_match = EVENT_RE.search(raw_line)
        if not event_match or current_image_stem is None:
            continue
        key = (current_image_stem, int(event_match.group("box_idx")))
        event_name = event_match.group("event")
        payload = _parse_key_values(event_match.group("rest"))
        payload["event"] = event_name
        payload["line"] = raw_line
        events.setdefault(key, []).append(payload)
    return events


def _merge_candidate(key, panel_record, json_record, log_events):
    merged = {
        "image_stem": key[0],
        "box_idx": key[1],
        "final_source": panel_record.get("final_source"),
        "panel_path": panel_record.get("panel_path"),
        "has_blade_evidence": True,
        "events": log_events,
    }
    if json_record:
        merged.update(json_record)
        merged["panel_path"] = panel_record.get("panel_path")
    if merged.get("trad_head_pos_frac") is None:
        merged["trad_head_pos_frac"] = -1.0
    if merged.get("hq_head_pos_frac") is None:
        merged["hq_head_pos_frac"] = -1.0
    return merged


def _compute_priority(candidate, trad_max, hq_min, min_gap):
    priority = 0
    reasons = []
    final_source = str(candidate.get("curr_source", candidate.get("final_source", "")))
    trad_pos = float(candidate.get("curr_trad_head_pos_frac", candidate.get("trad_head_pos_frac", -1.0)))
    hq_pos = float(candidate.get("curr_hq_head_pos_frac", candidate.get("hq_head_pos_frac", -1.0)))
    pos_gap = hq_pos - trad_pos if trad_pos >= 0 and hq_pos >= 0 else None

    if final_source == "trad":
        priority += 40
        reasons.append("current_final_is_trad")
    if candidate.get("curr_has_blade_evidence", candidate.get("has_blade_evidence", False)):
        priority += 10
        reasons.append("has_blade_evidence")
    for event in candidate.get("curr_events", candidate.get("events", [])):
        name = event.get("event")
        if name == "blade_head_keep_original":
            priority += 20
            reasons.append("blade_joint_considered_but_kept")
        elif name == "head_gate_block":
            priority += 12
            reasons.append("head_gate_blocked")
        elif name == "blade_trad_force_hq":
            priority -= 20
            reasons.append("already_switched_by_v4_2")
    if pos_gap is not None:
        candidate["head_pos_gap"] = pos_gap
        if trad_pos <= trad_max and hq_pos >= hq_min and pos_gap >= min_gap:
            priority += 35
            reasons.append("meets_v4_2_score_rule")
        elif pos_gap > 0:
            priority += min(15, int(round(pos_gap * 100)))
            reasons.append("hq_head_better_than_trad")
    else:
        candidate["head_pos_gap"] = None
    candidate["priority"] = priority
    candidate["priority_reasons"] = reasons
    return candidate


def _build_run_snapshot(save_dir: Path, log_path: Path):
    debug_dir = _resolve_debug_dir(save_dir)
    panel_records = _load_panel_records(debug_dir)
    json_records = _load_json_records(debug_dir)
    log_events = _load_log_events(log_path)
    merged = {}
    for key, panel_record in panel_records.items():
        merged[key] = _merge_candidate(
            key,
            panel_record=panel_record,
            json_record=json_records.get(key),
            log_events=log_events.get(key, []),
        )
    return {
        "save_dir": str(save_dir),
        "debug_dir": str(debug_dir),
        "candidate_count": len(merged),
        "candidates": merged,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prev-save-dir", type=str, required=True)
    parser.add_argument("--curr-save-dir", type=str, required=True)
    parser.add_argument("--prev-debug-log", type=str, default="")
    parser.add_argument("--curr-debug-log", type=str, default="")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--trad-max", type=float, default=0.04)
    parser.add_argument("--hq-min", type=float, default=0.05)
    parser.add_argument("--min-gap", type=float, default=0.02)
    args = parser.parse_args()

    prev_save_dir = Path(args.prev_save_dir).resolve()
    curr_save_dir = Path(args.curr_save_dir).resolve()
    prev_log = Path(args.prev_debug_log).resolve() if args.prev_debug_log else (prev_save_dir / "debug.log")
    curr_log = Path(args.curr_debug_log).resolve() if args.curr_debug_log else (curr_save_dir / "debug.log")

    prev_snapshot = _build_run_snapshot(prev_save_dir, prev_log)
    curr_snapshot = _build_run_snapshot(curr_save_dir, curr_log)

    all_keys = sorted(set(prev_snapshot["candidates"].keys()) | set(curr_snapshot["candidates"].keys()))
    rows = []
    for key in all_keys:
        prev_candidate = prev_snapshot["candidates"].get(key)
        curr_candidate = curr_snapshot["candidates"].get(key)
        row = {
            "image_stem": key[0],
            "box_idx": key[1],
            "prev_source": prev_candidate.get("final_source") if prev_candidate else None,
            "curr_source": curr_candidate.get("final_source") if curr_candidate else None,
            "changed": (
                prev_candidate is not None
                and curr_candidate is not None
                and prev_candidate.get("final_source") != curr_candidate.get("final_source")
            ),
            "prev_panel_path": prev_candidate.get("panel_path") if prev_candidate else None,
            "curr_panel_path": curr_candidate.get("panel_path") if curr_candidate else None,
        }
        if curr_candidate is not None:
            row.update(
                {
                    "curr_has_blade_evidence": curr_candidate.get("has_blade_evidence", False),
                    "curr_trad_head_pos_frac": curr_candidate.get("trad_head_pos_frac", -1.0),
                    "curr_hq_head_pos_frac": curr_candidate.get("hq_head_pos_frac", -1.0),
                    "curr_events": curr_candidate.get("events", []),
                }
            )
            row = _compute_priority(row, args.trad_max, args.hq_min, args.min_gap)
        else:
            row["priority"] = -1
            row["priority_reasons"] = ["missing_in_current"]
            row["head_pos_gap"] = None
        rows.append(row)

    rows.sort(key=lambda item: (-int(item.get("priority", -1)), item["image_stem"], item["box_idx"]))
    report = {
        "prev_save_dir": str(prev_save_dir),
        "curr_save_dir": str(curr_save_dir),
        "prev_candidate_count": prev_snapshot["candidate_count"],
        "curr_candidate_count": curr_snapshot["candidate_count"],
        "targetable_count": sum(1 for row in rows if row.get("curr_source") == "trad"),
        "rows": rows,
    }
    out_path = Path(args.output_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"saved report to {out_path}")
    for row in rows[:10]:
        print(
            f"{row['image_stem']} box{row['box_idx']:02d} "
            f"prev={row.get('prev_source')} curr={row.get('curr_source')} "
            f"priority={row.get('priority')} reasons={','.join(row.get('priority_reasons', []))}"
        )


if __name__ == "__main__":
    main()
