#!/usr/bin/env python3
"""Fetch pinned public annotations/audio and index candidates, never training labels."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import wave
import zipfile

from alimeeting import RangeReader, archive_location, candidate_occurrences, parse_textgrid


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(cache, manifest):
    resources = [(r, cache / "annotations" / r["name"]) for r in manifest["annotations"]]
    resources += [(r, cache / r["name"]) for r in manifest["audio"]]
    missing = []
    for resource, target in resources:
        if target.exists():
            if digest(target) != resource["sha256"]:
                raise ValueError(f"Cached resource digest mismatch: {target}")
        else:
            missing.append((resource, target))
    if not missing:
        return 0
    location = archive_location(manifest["archive"])
    if location["Size"] != manifest["archive_bytes"]:
        raise ValueError("Official ZIP size changed; review resource provenance")
    budget = (192 if any(p.suffix == ".wav" for _, p in missing) else 8) * 1024 * 1024
    with RangeReader(location["Url"], location["Size"], budget) as remote, zipfile.ZipFile(remote) as archive:
        for resource, target in missing:
            info = archive.getinfo(resource["member"])
            if info.file_size != resource["bytes"]:
                raise ValueError(f"Archive member size changed: {resource['name']}")
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_suffix(target.suffix + ".partial")
            with archive.open(info) as source, partial.open("wb") as output:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(block)
            if digest(partial) != resource["sha256"]:
                raise ValueError(f"Downloaded resource digest mismatch: {resource['name']}")
            partial.replace(target)
            print(json.dumps({"verified": str(target)}), flush=True)
        return remote.transferred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/baseline/alimeeting"))
    parser.add_argument("--report", type=Path, default=Path("build/reports/alimeeting-label-audit.json"))
    args = parser.parse_args()
    manifest_path = Path(__file__).with_name("alimeeting-resources.json")
    manifest = json.loads(manifest_path.read_text())
    transferred = prepare(args.cache, manifest)
    audio = {Path(row["name"]).stem: row for row in manifest["audio"]}
    for stem, row in audio.items():
        with wave.open(str(args.cache / row["name"])) as source:
            if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f"Unsupported Mandarin pilot audio: {stem}")
            if abs(source.getnframes() / 16000 - row["duration_seconds"]) > 1 / 16000:
                raise ValueError(f"Audio duration changed: {stem}")
    recordings = []
    for annotation in manifest["annotations"]:
        stem = Path(annotation["name"]).stem
        source = parse_textgrid((args.cache / "annotations" / annotation["name"]).read_bytes())
        candidates = []
        for interval in source["intervals"]:
            for candidate in candidate_occurrences(interval):
                candidates.append({"id": f"{stem}.{interval['index']}.{candidate['character_offset']}",
                                   "interval_index": interval["index"], **candidate})
        row = {"recording": stem, "session": "_".join(stem.split("_")[:2]), "speaker": stem.split("_")[-1],
               "annotation_sha256": annotation["sha256"], "annotation_end": source["end"],
               "utterances": len(source["intervals"]), "audio_available": stem in audio,
               "candidates": candidates}
        if stem in audio:
            if source["end"] > audio[stem]["duration_seconds"] + 1 / 16000:
                raise ValueError(f"Annotation exceeds audio: {stem}")
            row["audio"] = audio[stem]
        recordings.append(row)
    all_candidates = [candidate for row in recordings for candidate in row["candidates"]]
    totals = {"annotation_files": len(recordings), "utterances": sum(r["utterances"] for r in recordings),
              "target_character_occurrences": len(all_candidates),
              "filler_candidates": sum(r["candidate_kind"] == "filler_candidate" for r in all_candidates),
              "lexical_homograph_candidates": sum(r["candidate_kind"] == "lexical_homograph_candidate" for r in all_candidates),
              "isolated_target_tokens": sum(r["isolated_token"] for r in all_candidates),
              "downloaded_audio_seconds": sum(r["duration_seconds"] for r in audio.values()),
              "reviewed_filler_events": 0}
    result = {"schema_version": 1, "time": datetime.now().astimezone().isoformat(),
              "status": "candidate_index_not_training_labels", "license": manifest["license"],
              "license_source": manifest["license_source"], "attribution": manifest["attribution"],
              "manifest_sha256": digest(manifest_path), "prepare_sha256": digest(Path(__file__)),
              "parser_sha256": digest(Path(__file__).with_name("alimeeting.py")),
              "selection": manifest["selection"], "downloaded_bytes_this_run": transferred,
              "totals": totals, "recordings": recordings, "manual_labels_verified": False,
              "held_out_eligible": False,
              "limitations": ["Utterance times cannot be used as filler acoustic boundaries",
                              "Missing filler characters in transcription do not prove absence in audio",
                              "Lexical homographs and isolated tokens both require audio/semantic review",
                              "Survey and review selection is not a representative quality benchmark"]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"report": str(args.report), **totals}, ensure_ascii=False))


if __name__ == "__main__":
    main()
