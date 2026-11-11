"""Send previously unsubmitted cases after a no-words error; never retry a result."""

import json
import os
from pathlib import Path

import asr_suite as a

OUTPUT = a.e.ROOT / "build/research/qwen-audio31-asr-completed-v1"


def no_words_failure(result):
    if result["status"] != "failed":
        return True
    try:
        body = json.loads(result.get("error_body", "{}"))
    except json.JSONDecodeError:
        return False
    return body.get("message") == "ASR_RESPONSE_HAVE_NO_WORDS"


def main():
    folder = a.OUTPUT
    protocol = a.verify(folder)
    a.e.require((folder / "summary.json").exists(), "Initial batch must finish before continuation")
    a.e.require(not OUTPUT.exists(), "Continuation output already exists")
    key = os.getenv("ALIYUN_API_KEY", "").strip()
    a.e.require(key, "ALIYUN_API_KEY is missing")
    missing = []
    for name in protocol["profiles"]:
        for path in (folder / name).glob("*.json"):
            a.e.require(no_words_failure(a.e.renderer.read(path)), "Unresolved transport/configuration failure")
        missing.extend({"profile": name, "job": job} for job in protocol["jobs"]
                       if not (folder / name / (job["id"] + ".json")).exists())
    OUTPUT.mkdir()
    a.e.save(OUTPUT / "continuation.json", {"prepared_utc": a.e.now(),
        "prior_summary_sha256": a.e.renderer.sha(folder / "summary.json"),
        "script_sha256": a.e.renderer.sha(__file__), "missing": missing,
        "policy": "Continue only never-submitted jobs after input-specific no-words error. "
                  "Existing successful and failed responses stay unchanged; no retries."})
    for item in missing:
        name, job = item["profile"], item["job"]
        result = {"id": job["id"], "profile": name, "model": protocol["profiles"][name]["model"],
                  "protocol_sha256": a.e.renderer.sha(folder / "protocol.json"), "pcm_sha256": job["pcm_sha256"]}
        a.recognize(a.e.source_pcm(job).tobytes(), protocol["profiles"][name], key, result)
        a.e.save(folder / name / (job["id"] + ".json"), result)
        print(json.dumps({"profile": name, "case": job["id"], "status": result["status"]}), flush=True)
        a.e.require(no_words_failure(result), "New transport/configuration failure; stopped")
    (OUTPUT / "protocol.json").write_bytes((folder / "protocol.json").read_bytes())
    for name in protocol["profiles"]:
        (OUTPUT / name).symlink_to(folder / name, target_is_directory=True)
    summary = a.evaluate(OUTPUT)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
