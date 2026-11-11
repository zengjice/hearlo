"""Fixed Qwen3.8-Omni quality experiment on existing public clips, never live audio."""

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import time
import urllib.error
import urllib.request
import wave

import numpy as np

import experiment as e
from score import references as reference_masks

MODEL = "qwen3.8-omni-flash"
URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
OUTPUT = e.ROOT / "build/research/qwen38-omni-flash-v1"
SOURCE = e.ROOT / "build/research/qwen-audio31-realtime-v3"
PARAMETERS = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True},
              "reasoning_effort": "xhigh", "max_tokens": 4096}
TIMEOUT = 90
MAX_BYTES = 1024 * 1024
MIN_FREE = 16 * 1024 ** 3


def request_body(pcm):
    wav = io.BytesIO()
    with wave.open(wav, "wb") as writer:
        writer.setparams((1, 2, e.RATE, 0, "NONE", "not compressed"))
        writer.writeframes(pcm.tobytes())
    data = base64.b64encode(wav.getvalue()).decode("ascii")
    e.require(len(data) < 10_000_000, "Audio exceeds documented Base64 limit")
    return {**PARAMETERS, "messages": [{"role": "user", "content": [
        {"type": "text", "text": e.PROMPT + f"\nClip duration: {len(pcm) / e.RATE:.7f} seconds."},
        {"type": "input_audio", "input_audio": {"data": "data:;base64," + data, "format": "wav"}},
    ]}]}


def consume(lines, result, started):
    """Retain raw SSE evidence; only completed answer content can form an edit plan."""
    size, done, finish, model_seen = 0, False, None, False
    data_lines = []
    result.update(text="", reasoning="", events=[])
    for line in lines:
        size += len(line)
        e.require(size <= MAX_BYTES, "Response exceeded byte budget")
        line = line.decode("utf-8").rstrip("\r\n")
        if line.startswith(":"):
            continue
        if line:
            e.require(line.startswith("data:"), "Unexpected SSE field")
            data_lines.append(line[5:].lstrip(" "))
            continue
        if not data_lines:
            continue
        data, data_lines = "\n".join(data_lines), []
        elapsed = time.monotonic() - started
        result["events"].append({"received_s": elapsed, "data": data})
        if data == "[DONE]":
            done = True
            break
        item = json.loads(data)
        e.require(not item.get("error"), "API returned error event")
        if item.get("model"):
            e.require(item["model"] == MODEL, "Unexpected echoed model ID")
            model_seen = True
        if item.get("usage"):
            result["usage"] = item["usage"]
        choices = item.get("choices", [])
        e.require(isinstance(choices, list) and len(choices) <= 1, "Unexpected choices")
        if not choices:
            continue
        choice = choices[0]
        e.require(choice.get("index") == 0, "Unexpected choice index")
        delta = choice.get("delta", {})
        e.require(not delta.get("tool_calls") and not delta.get("refusal"), "Non-answer output")
        for key, target in (("content", "text"), ("reasoning_content", "reasoning")):
            part = delta.get(key)
            if part:
                e.require(isinstance(part, str) and finish is None, "Invalid content after finish")
                result[target] += part
                result.setdefault("first_" + target + "_s", elapsed)
        if choice.get("finish_reason") is not None:
            e.require(finish is None, "Duplicate finish")
            finish = choice["finish_reason"]
            result["finish_reason"] = finish
    result["response_bytes"] = size
    e.require(done and not data_lines, "Incomplete SSE response")
    e.require(model_seen, "Missing echoed model ID")
    e.require(finish == "stop", "Response did not finish normally")
    e.require(bool(result["text"].strip()), "Empty answer")
    result["status"] = "completed"


def prepare(output):
    source = e.verify(SOURCE)
    e.require(shutil.disk_usage(e.ROOT).free >= MIN_FREE, "Less than 16 GiB free")
    files = list(source["source_hashes"])
    files += [str(Path(__file__).relative_to(e.ROOT)),
              "Tools/QwenAudioExperiment/test_omni_flash.py",
              str((SOURCE / "protocol.json").relative_to(e.ROOT)),
              "build/research/model-evaluation-isolation-v1/reservation.json",
              "build/research/model-evaluation-isolation-zh-v1/reservation.json",
              "build/review/model-quality-pilot-v1/review.csv"]
    core = e.renderer.load_core(e.renderer.CORE)
    checks = e.renderer.preflight(core)
    for job in source["jobs"]:
        pcm = e.source_pcm(job)
        body = request_body(pcm)
        e.require("reference" not in json.dumps(body), "Reference leaked into request")
        off, _ = e.renderer.native_pcm(pcm.astype(np.float32) / 32768, [], core)
        e.require(np.array_equal(e.renderer.quantize(off), pcm), "Bypass PCM differs")
    output.mkdir(parents=True, exist_ok=False)
    e.save(output / "protocol.json", {
        "prepared_utc": e.now(), "model": MODEL, "endpoint": URL, "parameters": PARAMETERS,
        "prompt": e.PROMPT, "jobs": source["jobs"], "packages": source["packages"],
        "source_hashes": {p: e.renderer.sha(e.ROOT / p) for p in files},
        "native_preflight": checks, "bypass_exact_jobs": len(source["jobs"]),
        "hypothesis": "New native audio-semantic model improves protection and filler coverage without training.",
        "budget": {"maximum_requests": 39, "timeout_s": TIMEOUT, "maximum_response_bytes": MAX_BYTES,
                   "min_free_bytes": MIN_FREE, "answer_max_tokens": 4096,
                   "reasoning_tokens_capped_by_request": False},
        "policy": "One fixed xhigh configuration, original prompt, 37 existing clips plus silence and repeat; "
                  "serial requests, no retries, stop batch on transport/service failure; invalid JSON plans count "
                  "as failed bypass clips, never repaired. No reference text/timestamps supplied. No training, "
                  "holdout content, live capture, model download or product integration.",
        "continue_quality_only_if": {"effective_english_minimum": 12, "english_denominator": 17,
                                    "normal_frames_6db_maximum": 0, "uncertain_frames_6db_maximum": 0,
                                    "all_plans_valid": True, "silence_unchanged": True,
                                    "repeat_exact_plan": True},
        "limits": e.LIMITS,
    })
    return {"prepared": True, "jobs": len(source["jobs"])}


def verify(output):
    protocol = e.renderer.read(output / "protocol.json")
    e.require(protocol["model"] == MODEL and protocol["parameters"] == PARAMETERS
              and protocol["prompt"] == e.PROMPT and protocol["endpoint"] == URL, "Protocol changed")
    for path, expected in protocol["source_hashes"].items():
        e.require(e.renderer.sha(e.ROOT / path) == expected, "Dependency changed: " + path)
    for package, expected in protocol["packages"].items():
        e.require(e.importlib.metadata.version(package) == expected, "Dependency version changed")
    for job in protocol["jobs"]:
        e.require(hashlib.sha256(e.source_pcm(job).tobytes()).hexdigest() == job["pcm_sha256"], "PCM changed")
    return protocol


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Refusing API redirect")


def deadline(signum, frame):
    raise TimeoutError("Request exceeded total deadline")


def run(output):
    protocol = verify(output)
    key = os.environ.get("ALIYUN_API_KEY", "").strip()
    e.require(bool(key), "ALIYUN_API_KEY missing")
    result_dir = output / "results"
    result_dir.mkdir()
    e.save(output / "execution.json", {"started_utc": e.now(), "protocol_sha256": e.renderer.sha(output / "protocol.json"),
                                      "credential_env": "ALIYUN_API_KEY", "region": "beijing"})
    opener = urllib.request.build_opener(NoRedirect())
    previous = signal.signal(signal.SIGALRM, deadline)
    try:
        for job in protocol["jobs"]:
            e.require(shutil.disk_usage(e.ROOT).free >= MIN_FREE, "Less than 16 GiB free")
            body = json.dumps(request_body(e.source_pcm(job)), ensure_ascii=False).encode()
            row = {"id": job["id"], "status": "failed", "started_utc": e.now(),
                   "protocol_sha256": e.renderer.sha(output / "protocol.json"), "pcm_sha256": job["pcm_sha256"],
                   "request_sha256": hashlib.sha256(body).hexdigest(), "request_bytes": len(body)}
            request = urllib.request.Request(URL, body, headers={"Authorization": "Bearer " + key,
                         "Content-Type": "application/json", "Accept": "text/event-stream"})
            started = time.monotonic()
            signal.setitimer(signal.ITIMER_REAL, TIMEOUT)
            try:
                with opener.open(request, timeout=TIMEOUT) as response:
                    row.update(http_status=response.status, response_content_type=response.headers.get("Content-Type"))
                    e.require(response.headers.get_content_type() == "text/event-stream", "Expected SSE content type")
                    consume(response, row, started)
            except urllib.error.HTTPError as error:
                row.update(http_status=error.code, error_body=error.read(65536).decode(errors="replace"))
            except Exception as error:
                row.update(error_type=type(error).__name__, error=str(error)[:1000])
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            row["response_s"] = time.monotonic() - started
            row = json.loads(json.dumps(row, ensure_ascii=False).replace(key, "[REDACTED]"))
            e.save(result_dir / (job["id"] + ".json"), row)
            print(json.dumps({k: row.get(k) for k in ("id", "status", "http_status", "response_s", "error_type")}), flush=True)
            if row["status"] != "completed":
                break
    finally:
        signal.signal(signal.SIGALRM, previous)
    return evaluate(output)


def evaluate(output):
    protocol = verify(output)
    protocol_sha = e.renderer.sha(output / "protocol.json")
    cases = {c["id"]: c for c in e.renderer.read(e.COHORT)["cases"]}
    core = e.renderer.load_core(e.renderer.CORE)
    audio_dir = output / "audio"
    audio_dir.mkdir()
    rows, response_times, usage = [], [], []
    for job in protocol["jobs"]:
        path = output / "results" / (job["id"] + ".json")
        result = e.renderer.read(path) if path.exists() else None
        row = {"id": job["id"], "kind": job["kind"], "language": job.get("language"), "status": "missing", "plan": None}
        if result:
            e.require(result["id"] == job["id"] and result["protocol_sha256"] == protocol_sha
                      and result["pcm_sha256"] == job["pcm_sha256"], "Result provenance mismatch")
            row.update(status=result["status"], result_sha256=e.renderer.sha(path), response_s=result["response_s"])
            response_times.append(result["response_s"])
            if result.get("usage"):
                usage.append(result["usage"])
            if result["status"] == "completed":
                try:
                    row["plan"] = e.parse_plan(result["text"], job["frames"])
                except (ValueError, TypeError, KeyError) as error:
                    row.update(status="invalid_plan", error=str(error))
        source = e.source_pcm(job)
        intervals = row["plan"]["intervals"] if row["plan"] else []
        commands = e.renderer.commands(intervals, 10 ** (e.DB / 20))
        gain = e.renderer.render_gain(len(source), commands, core)
        pcm, stats = e.renderer.native_pcm(source.astype(np.float32) / 32768, commands, core)
        values = e.renderer.quantize(pcm)
        e.require(stats["not_arrived"] == 0, "Offline replay missed command")
        e.require(np.array_equal(values, e.renderer.quantize(source.astype(np.float32) / 32768 * gain)), "PCM/gain differ")
        e.require(np.array_equal(values[gain == 1], source[gain == 1]), "Unselected audio changed")
        row.update(changed_samples=int(np.count_nonzero(values != source)),
                   output_pcm_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                   gain_sha256=hashlib.sha256(gain.tobytes()).hexdigest())
        if row["changed_samples"]:
            wav = audio_dir / (job["id"] + ".wav")
            e.renderer.write_wave(wav, values)
            row.update(wav=str(wav.relative_to(output)), wav_sha256=e.renderer.sha(wav),
                       license=job.get("license"), attribution=job.get("attribution"))
        row["english_reference"] = None
        if job["kind"] == "cohort" and job["language"] == "en":
            row["english_reference"] = e.english_score(gain, cases[job["case"]])
            masks, _, _ = reference_masks(cases[job["case"]], len(gain))
            row["english_reference"].update({k + "_frames_any": int(np.count_nonzero((gain < 1) & mask))
                                               for k, mask in masks.items()})
        rows.append(row)
    english = [r["english_reference"] for r in rows if r["english_reference"]]
    fields = ("complete_long_targets", "half_covered", "provisional_clean", "normal_attenuated_frames",
              "uncertain_attenuated_frames", "target_attenuated_frames", "unannotated_attenuated_frames",
              "normal_frames_any", "uncertain_frames_any")
    totals = {field: sum(r[field] for r in english) for field in fields}
    e.require(totals["complete_long_targets"] == 17, "English denominator changed")
    statuses = {s: sum(r["status"] == s for r in rows) for s in ("completed", "invalid_plan", "failed", "missing")}
    silence, repeat, first = rows[0], rows[-1], rows[1]
    repeat_exact = repeat["plan"] == first["plan"] if repeat["plan"] and first["plan"] else None
    all_valid = statuses["completed"] == 39
    expand = (all_valid and silence["changed_samples"] == 0 and repeat_exact is True
              and totals["provisional_clean"] >= 12
              and totals["normal_attenuated_frames"] == totals["uncertain_attenuated_frames"] == 0)
    summary = {"model": MODEL, "protocol_sha256": protocol_sha, "statuses": statuses,
               "english_provisional_including_failed_keep": totals,
               "changed_clips_by_language": {lang: sum(r["changed_samples"] > 0 for r in rows
                    if r["kind"] == "cohort" and r["language"] == lang) for lang in ("en", "zh")},
               "silence_unchanged": silence["changed_samples"] == 0,
               "silence_empty_events": silence["plan"]["events"] == [] if silence["plan"] else None,
               "repeat_exact_plan": repeat_exact, "all_plans_valid": all_valid,
               "request_seconds_p50_p95_max": np.quantile(response_times, [.5, .95, 1]).tolist() if response_times else None,
               "request_seconds_sum": sum(response_times), "usage_responses": len(usage),
               "usage_totals": {k: sum(u.get(k, 0) for u in usage) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
               "continue_quality_research": expand, "quality_gate_passed": None,
               "latency_gate_passed": None, "model_enabled": False, "limits": e.LIMITS, "clips": rows}
    e.save(output / "summary.json", summary)
    return {k: v for k, v in summary.items() if k != "clips"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = globals()[args.command](args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command != "prepare" and not result["all_plans_valid"]:
        parser.exit(2, "Incomplete or invalid outputs retained; no automatic retry.\n")


if __name__ == "__main__":
    main()
