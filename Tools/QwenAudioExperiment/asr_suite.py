"""Bounded Qwen Audio 3.1 ASR diagnostics; transcripts never drive product audio."""

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np
from websockets.sync.client import connect

import experiment as e

OUTPUT = e.ROOT / "build/research/qwen-audio31-asr-suite-v1"
SOURCE = e.ROOT / "build/research/qwen-audio31-realtime-v3/protocol.json"
HTTP_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
WS_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
PROFILES = {
    "flash": {"model": "qwen-audio-3.1-asr-flash", "parameters": {"format": "wav", "sample_rate": "16000"}},
    "message": {"model": "qwen-audio-3.1-asr-flash-message", "parameters": {
        "format": "pcm", "sample_rate": 16000, "intermediate_result_enabled": True,
        "disfluency_removal_enabled": False}},
    "message-polished": {"model": "qwen-audio-3.1-asr-flash-message", "parameters": {
        "format": "pcm", "sample_rate": 16000, "intermediate_result_enabled": True,
        "disfluency_removal_enabled": True}},
    "streaming": {"model": "qwen-audio-3.1-asr-flash-streaming", "parameters": {
        "format": "pcm", "sample_rate": 16000}},
}
LIMITS = ("Previously seen public clips. Word matching is not semantic filler classification. "
          "Offline lexical gain replay assumes the final plan is known early. Paced replay uses "
          "observed receipt times, excludes EOF output, and omits product scheduling overhead. "
          "English public labels are provisional; no Chinese accuracy or physical latency claim.")


def flash(pcm, profile, key, result):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, e.RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    data = "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    body = {**profile, "input": {"messages": [{"role": "user", "content": [
        {"type": "input_audio", "input_audio": {"data": data}}]}]}}
    request = urllib.request.Request(HTTP_URL, data=json.dumps(body).encode(), headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json", "X-DashScope-SSE": "disable"})
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=45) as response:
        event = json.load(response)
    result["events"] = [{"event": event, "received_s": time.monotonic() - started,
                         "after_finish": True, "sent_frames": len(pcm) // 2}]
    e.require(isinstance(event.get("output"), dict), "Missing ASR output")
    result.update(status="completed", usage=event.get("usage"))


def streamed(pcm, profile, key, result, url=WS_URL):
    task_id = uuid.uuid4().hex
    command = {"header": {"action": "run-task", "task_id": task_id, "streaming": "duplex"},
               "payload": {"task_group": "audio", "task": "asr", "function": "recognition",
                           **profile, "input": {}}}
    result["request"] = command
    started = time.monotonic()
    with connect(url, additional_headers={"Authorization": "Bearer " + key},
                 open_timeout=15, close_timeout=2, max_size=1048576) as ws:
        ws.send(json.dumps(command))
        ack = json.loads(ws.recv(timeout=15))
        result["events"].append({"event": ack, "received_s": None,
                                 "after_finish": False, "sent_frames": 0})
        e.require(ack.get("header", {}).get("task_id") == task_id
                  and ack["header"].get("event") == "task-started", "Task did not start")
        result["ready_s"] = time.monotonic() - started
        capture_start = time.monotonic()
        offset, finished = 0, False
        deadline = capture_start + len(pcm) / 32000 + 30
        result["send_schedule"] = []
        while True:
            current = time.monotonic()
            if current >= deadline:
                raise TimeoutError("Audio task deadline exceeded")
            end = min(offset + 640, len(pcm))
            due = capture_start + end / 32000
            if not finished and current >= due:
                ws.send(pcm[offset:end])
                result["send_schedule"].append({"end_frame": end // 2,
                    "sent_s": time.monotonic() - capture_start, "due_s": end / 32000})
                offset = end
                if offset == len(pcm):
                    result["finish_sent_s"] = time.monotonic() - capture_start
                    ws.send(json.dumps({"header": {"action": "finish-task", "task_id": task_id,
                                                    "streaming": "duplex"}, "payload": {"input": {}}}))
                    finished = True
                continue
            wait = deadline - current if finished else min(deadline, due) - current
            try:
                event = json.loads(ws.recv(timeout=max(0, wait)))
            except TimeoutError:
                continue
            received = time.monotonic() - capture_start
            result["events"].append({"event": event, "received_s": received,
                                     "after_finish": finished, "sent_frames": offset // 2})
            header = event.get("header", {})
            e.require(header.get("task_id") == task_id, "Unexpected task ID")
            e.require(header.get("event") != "task-failed", "ASR task failed; see server event")
            if header.get("event") == "task-finished":
                e.require(finished, "Task ended before all audio was sent")
                result.update(status="completed", usage=event.get("payload", {}).get("usage"),
                              completion_after_audio_s=received - len(pcm) / 32000)
                break


def recognize(pcm, profile, key, result):
    result.update(status="failed", started_utc=e.now(), events=[])
    started = time.monotonic()
    try:
        if profile["model"].endswith("-flash"):
            flash(pcm, profile, key, result)
        else:
            streamed(pcm, profile, key, result)
    except urllib.error.HTTPError as error:
        result.update(error_type="HTTPError", http_status=error.code,
                      error_body=error.read(65536).decode(errors="replace").replace(key, "[REDACTED]"))
    except Exception as error:
        result.update(error_type=type(error).__name__, error=str(error).replace(key, "[REDACTED]")[:1000])
    finally:
        result["total_s"] = time.monotonic() - started


def sentences(result):
    for observed in result["events"]:
        event = observed["event"]
        output = event.get("output", event.get("payload", {}).get("output", {}))
        if output.get("sentence"):
            sentence = output["sentence"]
            if not sentence.get("heartbeat"):
                yield sentence, observed


def token(text):
    parts = re.findall(r"[a-z]+|[\u4e00-\u9fff]+", text.lower())
    return parts[0] if len(parts) == 1 else ""


def candidates(sentence, frames):
    valid, invalid = [], []
    for word in sentence.get("words", []):
        normalized = token(word.get("text", ""))
        if normalized not in e.TARGETS:
            continue
        a, b = word.get("begin_time"), word.get("end_time")
        if (type(a) is not int or type(b) is not int or not 0 <= a < b <= frames / 16):
            invalid.append(word)
            continue
        valid.append({"start": a * 16, "end": b * 16, "token": normalized,
                      "fixed": word.get("fixed") is True})
    return valid, invalid


def plans(result, frames, full_clip):
    final, causal, first = {}, [], []
    seen_first, seen_stable = set(), set()
    for sentence, observed in sentences(result):
        if sentence.get("sentence_end") is True:
            final[sentence["sentence_id"]] = sentence
        words, _ = candidates(sentence, frames)
        for word in words:
            identity = (sentence["sentence_id"], word["start"], word["end"], word["token"])
            if identity not in seen_first:
                first.append({**word, "received_s": observed["received_s"],
                              "after_finish": observed["after_finish"]})
                seen_first.add(identity)
            stable = sentence.get("sentence_end") is True or word["fixed"]
            if (not full_clip and stable and not observed["after_finish"] and identity not in seen_stable
                    and word["end"] <= observed["sent_frames"]):
                causal.append({"start": word["start"], "end": word["end"],
                               "available_at": observed["received_s"], "gain": 10 ** (e.DB / 20)})
                seen_stable.add(identity)
    lexical, invalid = [], []
    for sid, sentence in sorted(final.items()):
        words, bad = candidates(sentence, frames)
        invalid.extend(bad)
        lexical.extend({**word, "id": f"{sid}-{index}"} for index, word in enumerate(words))
    return {"text": " ".join(s["text"] for _, s in sorted(final.items())), "candidates": lexical,
            "invalid_candidates": invalid, "intervals": e.renderer.merge(lexical),
            "causal_commands": sorted(causal, key=lambda c: c["available_at"]), "first_candidates": first}


def prepare(folder):
    original = e.verify(SOURCE.parent)
    e.require(not folder.exists(), "Output directory already exists")
    folder.mkdir(parents=True)
    protocol = {"prepared_utc": e.now(), "source_protocol": str(SOURCE.relative_to(e.ROOT)),
                "source_protocol_sha256": e.renderer.sha(SOURCE),
                "jobs": original["jobs"][1:-1] + [original["jobs"][0], original["jobs"][-1]],
                "profiles": PROFILES, "http_endpoint": HTTP_URL, "ws_endpoint": WS_URL,
                "script_sha256": e.renderer.sha(__file__), "limits": LIMITS,
                "policy": "39 requests/profile; no retries; stop failed profile but try other profiles. "
                          "No hotwords or reference text. Default VAD. Message polishing off/on fixed pair. "
                          "20ms actual pacing, no trailing silence, EOF explicitly excluded from causal actions. "
                          "Exact allowed word only; lexical gain is a diagnostic, never a semantic decision."}
    e.save(folder / "protocol.json", protocol)
    print(json.dumps({"prepared": True, "profiles": list(PROFILES), "max_requests": 156}))


def verify(folder):
    protocol = e.renderer.read(folder / "protocol.json")
    e.require(protocol["script_sha256"] == e.renderer.sha(__file__), "Runner changed")
    e.require(protocol["source_protocol_sha256"] == e.renderer.sha(SOURCE), "Source protocol changed")
    e.verify(SOURCE.parent)
    return protocol


def run(folder):
    key = os.getenv("ALIYUN_API_KEY", "").strip()
    e.require(key, "ALIYUN_API_KEY is missing")
    protocol = verify(folder)
    for name, profile in protocol["profiles"].items():
        results = folder / name
        results.mkdir()
        for job in protocol["jobs"]:
            result = {"id": job["id"], "profile": name, "model": profile["model"],
                      "protocol_sha256": e.renderer.sha(folder / "protocol.json"), "pcm_sha256": job["pcm_sha256"]}
            recognize(e.source_pcm(job).tobytes(), profile, key, result)
            e.save(results / (job["id"] + ".json"), result)
            print(json.dumps({"profile": name, "case": job["id"], "status": result["status"],
                              "seconds": result["total_s"]}), flush=True)
            if result["status"] != "completed":
                break
    return evaluate(folder)


def evaluate(folder):
    protocol = verify(folder)
    references = {c["id"]: c for c in e.renderer.read(e.COHORT)["cases"]}
    core = e.renderer.load_core(e.renderer.CORE)
    profiles = {}
    for name in protocol["profiles"]:
        rows = []
        audio_dir = folder / (name + "-audio")
        audio_dir.mkdir()
        for job in protocol["jobs"]:
            path = folder / name / (job["id"] + ".json")
            result = e.renderer.read(path) if path.exists() else None
            row = {"id": job["id"], "kind": job["kind"], "status": result["status"] if result else "missing"}
            if result:
                e.require(result["protocol_sha256"] == e.renderer.sha(folder / "protocol.json")
                          and result["pcm_sha256"] == job["pcm_sha256"], "Result provenance changed")
            if not result or result["status"] != "completed":
                rows.append(row)
                continue
            plan = plans(result, job["frames"], name == "flash")
            row.update(plan=plan, total_s=result["total_s"], usage=result.get("usage"))
            source = e.source_pcm(job)
            audio = source.astype(np.float32) / 32768
            variants = {}
            for variant in ("offline_lexical", "paced_stable"):
                commands = (e.renderer.commands(plan["intervals"], 10 ** (e.DB / 20))
                            if variant == "offline_lexical" else plan["causal_commands"])
                gain = e.renderer.render_gain(len(source), commands, core)
                rendered, _ = e.renderer.native_pcm(audio, commands, core)
                values = e.renderer.quantize(rendered)
                e.require(np.array_equal(values, e.renderer.quantize(audio * gain)), "Native PCM/gain mismatch")
                e.require(np.array_equal(values[gain == 1], source[gain == 1]), "Unselected PCM changed")
                changed = int(np.count_nonzero(values != source))
                data = {"changed_samples": changed, "attenuated_frames_6db": int(np.count_nonzero(gain <= 10 ** (-6 / 20))),
                        "english_reference": e.english_score(gain, references[job["case"]])
                        if job["kind"] == "cohort" and job["language"] == "en" else None}
                if changed:
                    wav = audio_dir / (job["id"] + "--" + variant + ".wav")
                    e.renderer.write_wave(wav, values)
                    data.update(wav=str(wav.relative_to(folder)), sha256=e.renderer.sha(wav),
                                license=job.get("license"), attribution=job.get("attribution"))
                variants[variant] = data
            row["variants"] = variants
            rows.append(row)
        totals = {}
        for variant in ("offline_lexical", "paced_stable"):
            english = [r["variants"][variant]["english_reference"] for r in rows if "variants" in r
                       and r["variants"][variant]["english_reference"]]
            totals[variant] = {field: sum(x[field] for x in english) for field in (
                "complete_long_targets", "half_covered", "provisional_clean", "normal_attenuated_frames",
                "uncertain_attenuated_frames", "target_attenuated_frames")}
        profiles[name] = {"statuses": {status: sum(r["status"] == status for r in rows)
                                       for status in ("completed", "failed", "missing")},
                          "scored_english_targets": totals["offline_lexical"]["complete_long_targets"],
                          "expected_english_targets": 17, "english_provisional": totals, "clips": rows}
    summary = {"profiles": profiles, "limits": LIMITS, "product_enabled": False}
    e.save(folder / "summary.json", summary)
    return {name: {k: v for k, v in info.items() if k != "clips"} for name, info in profiles.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.output)
        else:
            summary = run(args.output) if args.command == "run" else evaluate(args.output)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            if any(info["statuses"]["completed"] != 39 for info in summary.values()):
                parser.exit(2, "Some profiles did not complete; see saved errors\n")
    except (ValueError, OSError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
