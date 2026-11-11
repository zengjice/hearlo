"""Validation for human-reviewed Mandarin candidates; no implicit label completion."""

import hashlib
import json
import math


REVIEW_FIELDS = ("reviewed_usage", "reviewed_start", "reviewed_end", "overlap", "reviewer", "notes")
IMMUTABLE_FIELDS = ("candidate_id", "clip", "recording", "speaker", "clip_start", "clip_end",
                    "utterance_start", "utterance_end", "text", "character", "character_offset", "candidate_kind")


def immutable_digest(rows):
    frozen = [{key: str(row[key]) for key in IMMUTABLE_FIELDS} for row in rows]
    frozen.sort(key=lambda row: row["candidate_id"])
    return hashlib.sha256(json.dumps(frozen, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_reviews(rows):
    reviewed, pending, ids = [], [], set()
    for row in rows:
        identity = row["candidate_id"]
        if identity in ids:
            raise ValueError(f"Duplicate candidate: {identity}")
        ids.add(identity)
        if not any(row[key].strip() for key in REVIEW_FIELDS):
            pending.append(identity)
            continue
        usage = row["reviewed_usage"].strip()
        overlap = row["overlap"].strip()
        reviewer = row["reviewer"].strip()
        if usage not in {"filler", "semantic", "backchannel", "non_target", "uncertain"}:
            raise ValueError(f"Missing or invalid reviewed_usage: {identity}")
        if not reviewer or overlap not in {"yes", "no", "uncertain"}:
            raise ValueError(f"Reviewer and overlap judgment are required: {identity}")
        start_text, end_text = row["reviewed_start"].strip(), row["reviewed_end"].strip()
        if bool(start_text) != bool(end_text) or (usage in {"filler", "semantic"} and not start_text):
            raise ValueError(f"Both acoustic boundaries are required: {identity}")
        start, end = None, None
        if start_text:
            start, end = float(start_text), float(end_text)
            if not math.isfinite(start) or not math.isfinite(end) or not float(row["clip_start"]) <= start < end <= float(row["clip_end"]):
                raise ValueError(f"Boundaries must use original recording seconds within this clip: {identity}")
        reviewed.append({"candidate_id": identity, "recording": row["recording"], "speaker": row["speaker"],
                         "character": row["character"], "usage": usage, "start": start, "end": end,
                         "overlap": overlap, "reviewer": reviewer, "notes": row["notes"].strip(),
                         "isolated_filler_training_candidate": usage == "filler" and overlap == "no" and row["character"] in {"呃", "额"}})
    return reviewed, pending
