"""Optimistic timing diagnostic. It cannot establish attenuation or semantic safety."""


def remaining_fraction(event, available_at, buffer_seconds):
    duration = event["end"] - event["start"]
    return max(0.0, min(1.0, (event["end"] - max(event["start"], available_at - buffer_seconds)) / duration))


def score(events, detections, duration, buffer_seconds, custom_rules=None):
    events = [e for e in events if e["start"] >= 0 and e["end"] <= duration]
    matches = {e["id"]: [] for e in events}
    unmatched = 0
    for detection in detections:
        # Arrival is measured independently of the model's token timestamps.
        # The generous +750ms window is for diagnosis, never a production boundary.
        candidates = [e for e in events if e["keyword"] == detection["keyword"]
                      and e["start"] <= detection["available_at"] <= e["end"] + .75]
        if not candidates:
            unmatched += 1
            continue
        event = min(candidates, key=lambda e: abs(e["end"] - detection["available_at"]))
        matches[event["id"]].append(detection)
    rows = []
    for event in events:
        found = matches[event["id"]]
        earliest = min((d["available_at"] for d in found), default=None)
        rows.append({**event, "first_available_at": earliest,
                     "optimistic_remaining_fraction": remaining_fraction(event, earliest, buffer_seconds) if earliest is not None else 0})
    long_rows = [row for row in rows if row["end"] - row["start"] >= .3 - 1e-9]
    viable = sum(row["optimistic_remaining_fraction"] >= .5 for row in long_rows)
    result = {"label_events": len(rows), "long_label_events": len(long_rows),
            "matched_label_events": sum(row["first_available_at"] is not None for row in rows),
            "long_events_with_half_remaining_optimistic": viable,
            "optimistic_long_event_fraction": viable / len(long_rows) if long_rows else None,
            "unmatched_detections": unmatched,
            "unmatched_detections_per_hour": unmatched / duration * 3600,
            "actual_attenuation_verified": False, "semantic_safety_verified": False,
            "interpretation": "Oracle-boundary timing estimate on provisional labels, without gain ramps. Unmatched detections are review candidates, not verified semantic damage. No acceptance claim.",
            "events": rows}
    if custom_rules is not None:
        rule_rows = []
        for rule in custom_rules:
            occurrences = [row for row in rows if row["keyword"] == rule]
            viable_count = sum(row["optimistic_remaining_fraction"] * (row["end"] - row["start"]) >= .06 for row in occurrences)
            rule_rows.append({"rule": rule, "occurrences": len(occurrences), "optimistically_viable_occurrences": viable_count,
                              "more_than_half_viable": bool(occurrences) and viable_count > len(occurrences) / 2})
        result["custom_rules"] = rule_rows
        result["custom_rules_with_more_than_half_viable_optimistic"] = sum(row["more_than_half_viable"] for row in rule_rows)
        result["custom_rule_count"] = len(custom_rules)
    return result
