"""Check saved ASR artifacts and distinguish recognition from usable arrival time."""

import json
import os
from pathlib import Path

import numpy as np

import asr_suite as a
from finish_asr_suite import OUTPUT
from score import references as reference_masks


def distribution(values):
    if not values:
        return None
    return {"count": len(values), "min": min(values), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": max(values)}


def whole_word_sentence(sentence):
    text, cursor, kept, rejected = sentence.get("text", "").lower(), 0, [], []
    for word in sentence.get("words", []):
        raw = word.get("text", "").strip().lower()
        at = text.find(raw, cursor) if raw else -1
        end = at + len(raw)
        candidate = a.token(raw) in a.e.TARGETS
        internal = ((at > 0 and text[at - 1].isascii() and text[at - 1].isalpha())
                    or (end < len(text) and text[end].isascii() and text[end].isalpha()))
        if candidate and (at < 0 or internal):
            rejected.append(word)
        else:
            kept.append(word)
        if at >= 0:
            cursor = end
    return {**sentence, "words": kept}, rejected


def check_english_word_boundaries(result):
    checked = 0
    for sentence, _ in a.sentences(result):
        _, rejected = whole_word_sentence(sentence)
        a.e.require(not rejected, "Candidate is an internal English subword or cannot be located")
        checked += sum(a.token(word.get("text", "")) in a.e.TARGETS for word in sentence.get("words", []))
    return checked


def arrival_diagnostics(result, reference, frames):
    _, _, events = reference_masks(reference, frames)
    observations = []
    for sentence, observed in a.sentences(result):
        if observed["after_finish"]:
            continue
        words, _ = a.candidates(whole_word_sentence(sentence)[0], frames)
        for word in words:
            if word["end"] <= observed["sent_frames"]:
                observations.append({**word, "received_s": observed["received_s"],
                                     "stable": sentence.get("sentence_end") is True or word["fixed"]})
    result_rows = []
    for event in events:
        begin, end = event["sample_interval"]
        matched = [o for o in observations if min(o["end"], end) > max(o["start"], begin)]
        first = min((o["received_s"] for o in matched), default=None)
        stable = min((o["received_s"] for o in matched if o["stable"]), default=None)
        remaining = (max(0, end / 16000 - max(begin / 16000, first - .1))
                     if first is not None else 0)
        result_rows.append({"id": event["id"], "reference_interval": [begin, end],
                            "first_candidate_s": first, "first_stable_s": stable,
                            "first_lag_from_end_s": first - end / 16000 if first is not None else None,
                            "stable_lag_from_end_s": stable - end / 16000 if stable is not None else None,
                            "optimistic_half_remaining_at_first": remaining >= (end - begin) / 32000})
    return result_rows


def provisional_gain(result, job, core, output, name):
    commands, seen = [], set()
    for sentence, observed in a.sentences(result):
        if observed["after_finish"]:
            continue
        words, _ = a.candidates(whole_word_sentence(sentence)[0], job["frames"])
        for word in words:
            identity = (sentence["sentence_id"], word["start"], word["end"], word["token"])
            if word["end"] <= observed["sent_frames"] and identity not in seen:
                commands.append({"start": word["start"], "end": word["end"],
                                 "available_at": observed["received_s"], "gain": 10 ** (-18 / 20)})
                seen.add(identity)
    source = a.e.source_pcm(job)
    audio = source.astype(np.float32) / 32768
    gain = a.e.renderer.render_gain(len(source), commands, core)
    rendered, _ = a.e.renderer.native_pcm(audio, commands, core)
    values = a.e.renderer.quantize(rendered)
    a.e.require(np.array_equal(values, a.e.renderer.quantize(audio * gain)), "Provisional PCM/gain mismatch")
    a.e.require(np.array_equal(values[gain == 1], source[gain == 1]), "Provisional untouched PCM changed")
    row = {"id": job["id"], "commands": commands, "changed_samples": int(np.count_nonzero(values != source))}
    if row["changed_samples"]:
        wav = output / (name + "--" + job["id"] + ".wav")
        a.e.renderer.write_wave(wav, values)
        row.update(wav=str(wav.relative_to(OUTPUT)), sha256=a.e.renderer.sha(wav),
                   license=job.get("license"), attribution=job.get("attribution"))
    return gain, row


def main():
    protocol = a.verify(OUTPUT)
    summary = a.e.renderer.read(OUTPUT / "summary.json")
    references = {c["id"]: c for c in a.e.renderer.read(a.e.COHORT)["cases"]}
    core = a.e.renderer.load_core(a.e.renderer.CORE)
    provisional_output = OUTPUT / "provisional-audio"
    provisional_output.mkdir(exist_ok=True)
    a.e.require(not any(provisional_output.iterdir()), "Provisional audio output already exists")
    report = {"checked_utc": a.e.now(), "summary_sha256": a.e.renderer.sha(OUTPUT / "summary.json"),
              "script_sha256": a.e.renderer.sha(__file__), "profiles": {}, "artifact_audit": "passed",
              "limits": a.LIMITS, "requested_models_only": "ASR responses do not echo model IDs; preserve exact request configuration."}
    for name, info in summary["profiles"].items():
        a.e.require(len(info["clips"]) == 39 and info["statuses"]["missing"] == 0, "Unsubmitted jobs remain")
        timings, lags, events, checks, waveforms = [], [], [], 0, 0
        ready_times, completion_times, candidate_headroom, subwords = [], [], [], []
        provisional_rows, provisional_scores = [], []
        for job, row in zip(protocol["jobs"], info["clips"]):
            raw = a.e.renderer.read(OUTPUT / name / (job["id"] + ".json"))
            a.e.require(raw["id"] == row["id"] == job["id"], "Case identity mismatch")
            a.e.require(raw["model"] == protocol["profiles"][name]["model"], "Requested model mismatch")
            a.e.require(raw["protocol_sha256"] == a.e.renderer.sha(OUTPUT / "protocol.json")
                        and raw["pcm_sha256"] == job["pcm_sha256"], "Result source mismatch")
            if raw["status"] != "completed":
                continue
            timings.append(raw["total_s"])
            a.e.require(a.plans(raw, job["frames"], name == "flash") == row["plan"], "Plan differs from raw response")
            if name != "flash":
                ready_times.append(raw["ready_s"])
                completion_times.append(raw["completion_after_audio_s"])
                for sentence, observed in a.sentences(raw):
                    if not observed["after_finish"]:
                        words, _ = a.candidates(whole_word_sentence(sentence)[0], job["frames"])
                        candidate_headroom.extend(word["end"] / 16000 + .1 - observed["received_s"]
                                                  for word in words if word["end"] <= observed["sent_frames"])
                request = raw["request"]["payload"]
                a.e.require(request["model"] == protocol["profiles"][name]["model"] and
                            request["parameters"] == protocol["profiles"][name]["parameters"] and
                            request["input"] == {}, "Request differs from frozen profile")
                sent = raw["send_schedule"]
                a.e.require(sent[-1]["end_frame"] == job["frames"], "Audio was truncated")
                last = 0
                for chunk in sent:
                    a.e.require(0 < chunk["end_frame"] - last <= 320, "Unexpected audio chunk")
                    a.e.require(chunk["due_s"] == chunk["end_frame"] / 16000 and
                                chunk["sent_s"] >= chunk["due_s"], "Future audio was sent early")
                    lags.append(chunk["sent_s"] - chunk["due_s"])
                    last = chunk["end_frame"]
                gain, provisional_row = provisional_gain(raw, job, core, provisional_output, name)
                provisional_rows.append(provisional_row)
                if job["kind"] == "cohort" and job["language"] == "en":
                    provisional_scores.append(a.e.english_score(gain, references[job["case"]]))
            if job.get("language") == "en":
                for sentence, observed in a.sentences(raw):
                    filtered, rejected = whole_word_sentence(sentence)
                    checks += check_english_word_boundaries({"events": [{"event": {"output": {"sentence": filtered}}}]})
                    if rejected:
                        a.e.require(not sentence.get("sentence_end") and not any(w.get("fixed") for w in rejected),
                                    "Subword changed final or stable scores; original scores cannot stand")
                        subwords.append({"id": job["id"], "text": sentence["text"], "words": rejected,
                                         "received_s": observed["received_s"], "after_finish": observed["after_finish"]})
                if job["kind"] == "cohort" and name != "flash":
                    events.extend(arrival_diagnostics(raw, references[job["case"]], job["frames"]))
            for data in row["variants"].values():
                if "wav" in data:
                    wav = OUTPUT / data["wav"]
                    a.e.require(a.e.renderer.sha(wav) == data["sha256"] and
                                len(a.e.renderer.pcm(wav)) == job["frames"], "WAV hash or length mismatch")
                    waveforms += 1
        controls = {r["kind"]: {"status": r["status"], "text": r.get("plan", {}).get("text"),
                    "candidates": r.get("plan", {}).get("candidates")} for r in info["clips"] if r["kind"] != "cohort"}
        language_counts = {}
        for language in ("en", "zh"):
            rows = [r for r, j in zip(info["clips"], protocol["jobs"])
                    if j["kind"] == "cohort" and j["language"] == language]
            language_counts[language] = {"cases": len(rows), "completed": sum(r["status"] == "completed" for r in rows),
                "final_candidates": sum(len(r.get("plan", {}).get("candidates", [])) for r in rows),
                "changed_offline_clips": sum(r.get("variants", {}).get("offline_lexical", {}).get("changed_samples", 0) > 0 for r in rows),
                "changed_paced_clips": sum(r.get("variants", {}).get("paced_stable", {}).get("changed_samples", 0) > 0 for r in rows)}
        report["profiles"][name] = {"statuses": info["statuses"], "total_s": distribution(timings),
            "ready_s": distribution(ready_times), "completion_after_audio_s": distribution(completion_times),
            "pre_eof_candidate_headroom_s": distribution(candidate_headroom),
            "pre_eof_candidates_with_positive_headroom": sum(value > 0 for value in candidate_headroom),
            "rejected_interim_subwords": subwords,
            "sending_lateness_s": distribution(lags), "english_target_observations_checked": checks,
            "languages": language_counts, "waveforms": waveforms, "controls": controls,
            "first_lag_from_reference_end_s": distribution([r["first_lag_from_end_s"] for r in events if r["first_lag_from_end_s"] is not None]),
            "stable_lag_from_reference_end_s": distribution([r["stable_lag_from_end_s"] for r in events if r["stable_lag_from_end_s"] is not None]),
            "optimistic_half_remaining_at_first": sum(r["optimistic_half_remaining_at_first"] for r in events),
            "provisional_policy_english": {field: sum(s[field] for s in provisional_scores) for field in (
                "complete_long_targets", "half_covered", "provisional_clean", "normal_attenuated_frames",
                "uncertain_attenuated_frames", "target_attenuated_frames")} if name != "flash" else None,
            "provisional_policy_clips": provisional_rows,
            "arrival_reference_events": events}
    key = os.environ.get("ALIYUN_API_KEY", "").encode()
    if key:
        for name in protocol["profiles"]:
            a.e.require(not any(key in p.read_bytes() for p in (OUTPUT / name).glob("*.json")), "Credential found in saved result")
    a.e.save(OUTPUT / "audit.json", report)
    print(json.dumps({name: {k: v for k, v in info.items() if k not in ("arrival_reference_events", "controls", "provisional_policy_clips")}
                      for name, info in report["profiles"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
