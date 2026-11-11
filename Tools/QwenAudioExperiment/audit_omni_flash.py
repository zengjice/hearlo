"""Recount frozen Omni outputs against original public word spans; never call API."""

import hashlib
import json
import os

import numpy as np

import omni_flash as o


def audit(output=o.OUTPUT):
    protocol = o.verify(output)
    summary = o.e.renderer.read(output / "summary.json")
    cases = {c["id"]: c for c in o.e.renderer.read(o.e.COHORT)["cases"]}
    rows = {r["id"]: r for r in summary["clips"]}
    core = o.e.renderer.load_core(o.e.renderer.CORE)
    totals = {k: 0 for k in summary["english_provisional_including_failed_keep"]}
    event_ids, timings, result_hashes, control_gains = [], [], {}, {}
    key = os.environ.get("ALIYUN_API_KEY", "")
    for job in protocol["jobs"]:
        path = output / "results" / (job["id"] + ".json")
        raw = path.read_text()
        assert not key or key not in raw
        result = json.loads(raw)
        row = rows[job["id"]]
        assert result["status"] == "completed", job["id"]
        assert o.e.renderer.sha(path) == row["result_sha256"]
        result_hashes[job["id"]] = row["result_sha256"]
        assert result["events"][-1]["data"] == "[DONE]"
        chunks = [json.loads(v["data"]) for v in result["events"][:-1]]
        assert {c["model"] for c in chunks if c.get("model")} == {o.MODEL}
        choices = [c for chunk in chunks for c in chunk.get("choices", [])]
        assert [c["finish_reason"] for c in choices if c.get("finish_reason")] == ["stop"]
        assert "".join(c.get("delta", {}).get("content") or "" for c in choices) == result["text"]
        assert "".join(c.get("delta", {}).get("reasoning_content") or "" for c in choices) == result["reasoning"]
        received = [v["received_s"] for v in result["events"]]
        assert received == sorted(received) and received[-1] <= result["response_s"]
        timings.append(result["response_s"])
        source = o.e.source_pcm(job)
        body = json.dumps(o.request_body(source), ensure_ascii=False).encode()
        assert hashlib.sha256(body).hexdigest() == result["request_sha256"]
        try:
            plan = o.e.parse_plan(result["text"], job["frames"])
        except (ValueError, TypeError, KeyError):
            assert row["status"] == "invalid_plan"
            plan = None
        assert plan == row["plan"]
        commands = o.e.renderer.commands(plan["intervals"] if plan else [], 10 ** (o.e.DB / 20))
        gain = o.e.renderer.render_gain(len(source), commands, core)
        actual, stats = o.e.renderer.native_pcm(source.astype(np.float32) / 32768, commands, core)
        actual = o.e.renderer.quantize(actual)
        expected = o.e.renderer.quantize(source.astype(np.float32) / 32768 * gain)
        assert stats["not_arrived"] == 0 and np.array_equal(actual, expected)
        assert hashlib.sha256(actual.tobytes()).hexdigest() == row["output_pcm_sha256"]
        assert hashlib.sha256(gain.tobytes()).hexdigest() == row["gain_sha256"]
        assert np.array_equal(actual[gain == 1], source[gain == 1])
        assert int(np.count_nonzero(actual != source)) == row["changed_samples"]
        if job["kind"] in ("silence", "repeat"):
            control_gains[job["id"]] = {"attenuated_frames_any": int(np.count_nonzero(gain < 1)),
                                         "events": plan["events"] if plan else None}
        if row.get("wav"):
            assert o.e.renderer.sha(output / row["wav"]) == row["wav_sha256"]
            assert np.array_equal(o.e.renderer.pcm(output / row["wav"]), actual)
        if job["kind"] != "cohort" or job["language"] != "en":
            continue
        # Independent mask construction and event arithmetic, without english_score().
        masks = {k: np.zeros(len(source), bool) for k in ("normal", "uncertain", "target", "annotated")}
        events = []
        for word in cases[job["case"]]["reference_not_gold"]["words"]:
            start, end = max(0, round(word["start"] * 16000)), min(len(source), round(word["end"] * 16000))
            category = "uncertain" if word["truncated"] or word["kind"] == "nonlexical_placeholder" else (
                "target" if word["kind"] == "filler_word_candidate" else "normal")
            masks[category][start:end] = True
            masks["annotated"][start:end] = True
            if category == "target" and not word["partial_word_at_clip_edge"] and end - start >= 4800:
                events.append((word["id"], start, end))
        lowered = gain <= 10 ** (-6 / 20)
        for k in ("normal", "uncertain", "target"):
            totals[k + "_attenuated_frames"] += int(np.count_nonzero(lowered & masks[k]))
        for k in ("normal", "uncertain"):
            totals[k + "_frames_any"] += int(np.count_nonzero((gain < 1) & masks[k]))
        totals["unannotated_attenuated_frames"] += int(np.count_nonzero(lowered & ~masks["annotated"]))
        expected_events = {ev["id"]: ev for ev in row["english_reference"]["events"]}
        assert set(expected_events) == {v[0] for v in events}
        for identifier, start, end in events:
            event_ids.append(identifier)
            totals["complete_long_targets"] += 1
            covered = int(np.count_nonzero(lowered[start:end]))
            half = covered * 2 >= end - start
            left, right = max(0, start - 3200), min(len(source), end + 3200)
            bad = np.count_nonzero((lowered & (masks["normal"] | masks["uncertain"]))[left:right])
            clean = bool(half and bad == 0)
            assert covered == expected_events[identifier]["attenuated_frames_6db"]
            assert clean == expected_events[identifier]["provisional_clean"]
            totals["half_covered"] += half
            totals["provisional_clean"] += clean
    assert totals == summary["english_provisional_including_failed_keep"]
    crisper_path = o.e.ROOT / "build/research/crisperwhisper-pretrained-v2/summary.json"
    crisper = o.e.renderer.read(crisper_path)
    prior_ids = [v["id"] for r in crisper["clips"] if r["english_reference"] for v in r["english_reference"]["events"]]
    assert len(set(event_ids)) == len(event_ids) == 17 and sorted(event_ids) == sorted(prior_ids)
    qwen_path = o.e.ROOT / "build/research/qwen-audio31-asr-completed-v1/summary.json"
    qwen = o.e.renderer.read(qwen_path)["profiles"]["streaming"]
    qwen_refs = [r["variants"]["offline_lexical"]["english_reference"] for r in qwen["clips"]]
    qwen_ids = [ev["id"] for ref in qwen_refs if ref for ev in ref["events"]]
    assert sorted(event_ids) == sorted(qwen_ids)
    source_manifest = o.e.renderer.read(output / "sources/manifest.json")
    for item in source_manifest["sources"]:
        assert o.e.renderer.sha(output / "sources" / (item["name"] + ".html")) == item["sha256"]
    assert np.array_equal(np.quantile(timings, [.5, .95, 1]), summary["request_seconds_p50_p95_max"])
    counts = summary["usage_totals"]
    result = {"passed": True, "jobs": len(protocol["jobs"]), "independently_recounted_english": totals,
              "same_17_event_ids_as_crisper_and_prior_qwen": True,
              "summary_sha256": o.e.renderer.sha(output / "summary.json"), "result_hashes": result_hashes,
              "audit_script_sha256": o.e.renderer.sha(__file__),
              "control_gain_diagnostics": control_gains,
              "silence_has_no_action": control_gains["control-silence"]["attenuated_frames_any"] == 0,
              "crisper_summary_sha256": o.e.renderer.sha(crisper_path),
              "qwen_streaming_summary_sha256": o.e.renderer.sha(qwen_path),
              "official_sources_manifest_sha256": o.e.renderer.sha(output / "sources/manifest.json"),
              "list_price_usage_estimate_cny": (counts["prompt_tokens"] * .8 + counts["completion_tokens"] * 2.7) / 1e6,
              "cost_note": "Based on returned usage and captured Beijing list price, before cache discounts; not billing proof.",
              "scope": "Original PCM, payload hashes, echoed model ID, SSE answer, native gains/PCM, event denominator, "
                       "protected-frame unions and frozen dependency/review/reservation hashes. Not human quality or physical latency."}
    o.e.save(output / "verification.json", result)
    return {k: v for k, v in result.items() if k != "result_hashes"}


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
