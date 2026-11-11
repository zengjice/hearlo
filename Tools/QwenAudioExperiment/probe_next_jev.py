"""Four bounded Beijing entry probes; unconfirmed IDs are not model benchmarks."""

import json
import os
import time
import urllib.error

import asr_suite as a

OUTPUT = a.e.ROOT / "build/research/qwen-audio-next-jev-access-v1/api-probes"
MODELS = (
    "qwen-audio-3.1-asr-flash",
    "qwen-audio-3.1-asr-flash-next",
    "qwen-audio-3.1-asr-next",
    "qwen-audio-jev",
)


def main():
    key = os.environ.get("ALIYUN_API_KEY", "").strip()
    a.e.require(key, "ALIYUN_API_KEY is missing")
    protocol = a.verify(a.OUTPUT)
    job = protocol["jobs"][0]
    pcm = a.e.source_pcm(job).tobytes()
    OUTPUT.mkdir()
    a.e.save(OUTPUT / "protocol.json", {
        "prepared_utc": a.e.now(), "script_sha256": a.e.renderer.sha(__file__),
        "source_protocol_sha256": a.e.renderer.sha(a.OUTPUT / "protocol.json"),
        "job": job, "models": MODELS, "endpoint": a.HTTP_URL,
        "parameters": a.PROFILES["flash"]["parameters"],
        "policy": "One known Flash control, then three unconfirmed ID hypotheses derived from published names. "
                  "Same valid audio body; no question or invented Jev decision schema. "
                  "At most four requests, no retries. Stop if control fails. Entry diagnosis only; "
                  "rejection does not establish global model unavailability or quality failure."})
    for index, model in enumerate(MODELS):
        result = {"model_requested": model, "id_confirmed": index == 0,
                  "started_utc": a.e.now(), "status": "failed", "events": [],
                  "pcm_sha256": job["pcm_sha256"]}
        started = time.monotonic()
        try:
            a.flash(pcm, {"model": model, "parameters": a.PROFILES["flash"]["parameters"]}, key, result)
        except urllib.error.HTTPError as error:
            result.update(http_status=error.code,
                          error_body=error.read(65536).decode(errors="replace").replace(key, "[REDACTED]"))
        except Exception as error:
            result.update(error_type=type(error).__name__, error=str(error).replace(key, "[REDACTED]")[:1000])
        result["total_s"] = time.monotonic() - started
        a.e.save(OUTPUT / (model + ".json"), result)
        print(json.dumps({k: v for k, v in result.items() if k not in ("events", "pcm_sha256")}), flush=True)
        if index == 0:
            a.e.require(result["status"] == "completed", "Control failed; hypothesis probes skipped")


if __name__ == "__main__":
    main()
