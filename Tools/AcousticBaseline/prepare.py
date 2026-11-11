#!/usr/bin/env python3
"""Make provisional AMI training features with a verified speaker-disjoint split."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import urllib.request
import wave
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
from features import HOP, SAMPLE_RATE, extract


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels_from_words(archive, session, frame_count):
    activity = np.zeros((4, frame_count), dtype=bool)
    normal = np.zeros(frame_count, dtype=bool)
    ambiguous = np.zeros(frame_count, dtype=bool)
    uncertain = np.zeros(frame_count, dtype=bool)
    targets = np.zeros((4, frame_count), dtype=np.int8)
    events = []
    warnings = []
    uncertain_tails = []
    first, last = frame_count, 0
    for slot, speaker in enumerate("ABCD"):
        root = ET.fromstring(archive.read(f"words/{session}.{speaker}.words.xml"))
        for event in root:
            if event.tag not in ("vocalsound", "gap"):
                continue
            if not {"starttime", "endtime"}.issubset(event.attrib):
                raise ValueError(f"Untimed nonword audio requires annotation review: {session}.{speaker}")
            start, end = float(event.attrib["starttime"]), float(event.attrib["endtime"])
            if not math.isfinite(start) or not math.isfinite(end):
                raise ValueError(f"Invalid nonword audio interval: {session}.{speaker}")
            if end == start:
                continue
            reversed_interval = end < start
            if reversed_interval:
                warnings.append({"speaker": speaker, "reason": "reversed_nonword_interval_quarantined",
                                 "word_ids": [event.attrib["{http://nite.sourceforge.net/}id"]],
                                 "original_interval_seconds": [start, end],
                                 "exclude_interval_seconds": [end, start]})
                # Quarantine the supplied range; this does not repair its acoustic boundaries.
                start, end = end, start
            a, b = max(0, int(start * 100)), min(frame_count, int(np.ceil(end * 100)))
            if a >= b:
                raise ValueError(f"Nonword audio annotation lies outside audio: {session}.{speaker}")
            uncertain[a:b] = True
            if reversed_interval:
                ambiguous[a:b] = True
        words = [word for word in root if word.tag == "w" and word.attrib.get("punc") != "true"]
        untimed = [i for i, word in enumerate(words) if not {"starttime", "endtime"}.issubset(word.attrib)]
        if untimed:
            first_untimed = untimed[0]
            if first_untimed == 0 or untimed != list(range(first_untimed, len(words))):
                raise ValueError(f"Untimed word inside speech requires annotation review: {session}.{speaker}")
            tail = float(words[first_untimed - 1].attrib["endtime"])
            uncertain_tails.append(max(0, int(tail * 100)))
            warnings.append({"speaker": speaker, "reason": "trailing_words_without_timestamps",
                             "exclude_from_seconds": tail,
                             "word_ids": [word.attrib["{http://nite.sourceforge.net/}id"] for word in words[first_untimed:]]})
            words = words[:first_untimed]
        for word in words:
            text = (word.text or "").strip().lower()
            start, end = float(word.attrib["starttime"]), float(word.attrib["endtime"])
            if end <= start:
                continue
            a, b = max(0, int(start * 100)), min(frame_count, int(np.ceil(end * 100)))
            if a >= b:
                raise ValueError(f"Annotation lies outside audio: {session} {start}:{end}")
            if not any(character.isalnum() for character in text):
                # A timed punctuation/unknown token is not evidence of lexical speech or silence.
                ambiguous[a:b] = True
                uncertain[a:b] = True
                warnings.append({"speaker": speaker, "reason": "nonlexical_word_interval_quarantined",
                                 "word_ids": [word.attrib["{http://nite.sourceforge.net/}id"]],
                                 "text": text, "exclude_interval_seconds": [start, end]})
                continue
            first, last = min(first, a), max(last, b)
            activity[slot, a:b] = True
            kind = {"um": 2, "uh": 3, "er": 4, "erm": 4}.get(text, 0)
            if kind:
                event = {"id": word.attrib["{http://nite.sourceforge.net/}id"],
                         "speaker": speaker, "keyword": text, "start": start, "end": end}
                if word.attrib.get("trunc") == "true":
                    ambiguous[a:b] = True
                    event["truncated"] = True
                    warnings.append({"speaker": speaker, "reason": "truncated_target_requires_usage_review",
                                     "word_ids": [event["id"]], "exclude_interval_seconds": [start, end]})
                else:
                    targets[slot, a:b] = kind
                events.append(event)
            else:
                normal[a:b] = True
    count = activity.sum(axis=0)
    labels = np.ones(frame_count, dtype=np.int64)
    labels[count >= 1] = 0
    filler = targets.max(axis=0)
    labels[(filler > 0) & (count == 1)] = filler[(filler > 0) & (count == 1)]
    labels[(filler > 0) & (count > 1)] = 1
    # One speaker can have adjacent word intervals sharing a quantized frame.
    labels[(labels >= 2) & (uncertain | normal)] = 1
    labels[ambiguous] = -100
    # Untranscribed lead/tail is not certified silence; exclude it from training loss.
    if uncertain_tails:
        last = min(last, *uncertain_tails)
    labels[:first] = -100
    labels[last:] = -100
    return labels, normal, sorted(events, key=lambda event: event["start"]), (first, last), warnings, uncertain


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/baseline"))
    parser.add_argument("--output", type=Path, default=Path(".cache/acoustic"))
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("sessions.json"))
    args = parser.parse_args()
    if (args.output / "dataset.json").exists():
        parser.error("Dataset output already exists; choose a new --output to preserve recorded experiments")
    args.output.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads(args.manifest.read_text())
    annotation = args.cache / "ami_public_manual_1.6.2.zip"
    if sha256(annotation) != "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d":
        raise ValueError("AMI annotation digest mismatch; run DetectorReplay/prepare.py first")
    splits = {}
    rows = []
    with ZipFile(annotation) as archive:
        metadata = {m.attrib["observation"]: m for m in ET.fromstring(archive.read("corpusResources/meetings.xml"))}
        for item in source_manifest["sessions"]:
            session, split = item["session"], item["split"]
            speakers = {s.attrib["global_name"] for s in metadata[session]}
            splits.setdefault(split, set()).update(speakers)
            for other, names in splits.items():
                if other != split and speakers & names:
                    raise ValueError(f"Speaker leakage: {session} vs {other}: {speakers & names}")
            audio = args.cache / f"{session}.Mix-Headset.wav"
            if not audio.exists():
                partial = audio.with_suffix(".partial")
                urllib.request.urlretrieve(item["url"], partial)
                if sha256(partial) != item["sha256"]:
                    raise ValueError(f"Download digest mismatch: {session}")
                partial.replace(audio)
            if sha256(audio) != item["sha256"]:
                raise ValueError(f"Audio digest mismatch: {session}")
            with wave.open(str(audio)) as source:
                if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                    raise ValueError(f"Unsupported PCM format: {session}")
                pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768
            features = extract(pcm)
            labels, normal, events, bounds, warnings, uncertain = labels_from_words(archive, session, len(features))
            path = args.output / f"{session}.npz"
            np.savez_compressed(path, features=features, labels=labels, normal_mask=normal, uncertain_mask=uncertain)
            row = {**item, "speakers": sorted(speakers), "duration_seconds": len(features) * HOP / SAMPLE_RATE,
                   "annotated_span_seconds": [value / 100 for value in bounds], "events": events,
                   "features_file": path.name, "features_sha256": sha256(path),
                   "class_frames": {str(c): int(np.count_nonzero(labels == c)) for c in range(5)},
                   "annotation_warnings": warnings,
                   "uncertain_nonword_frames": int(np.count_nonzero(uncertain)),
                   "ignored_frames": int(np.count_nonzero(labels == -100))}
            rows.append(row)
            print(json.dumps({"prepared": session, "split": split, "seconds": row["duration_seconds"],
                              "fillers": len(events), "class_frames": row["class_frames"]}), flush=True)
    result = {"schema_version": 2, "sessions": rows, "speaker_disjoint": True,
              "nonword_policy": "Timed vocalsound/gap intervals cannot be filler positives. Reversed finite intervals quarantine the range between endpoints from training without claiming corrected boundaries. Positive-duration word records without letters or digits are quarantined from training and protected as uncertain, not treated as lexical speech or silence. Zero-duration and discontinuity markers are not acoustic intervals. Uncertain mask retained for attenuation diagnostics.",
              "normal_overlap_policy": "Filler-positive frames intersecting normal-word protection are uncertain/keep, including same-speaker quantized boundaries. Event boundaries and protection masks remain unchanged.",
              "labels_status": "provisional_AMI_word_boundaries_without_manual_review",
              "license": "CC-BY-4.0", "attribution": "AMI Consortium, AMI Meeting Corpus",
              "source_manifest_sha256": sha256(args.manifest),
              "feature_config": {"sample_rate": SAMPLE_RATE, "window_ms": 20, "hop_ms": 10, "mel_bins": 40, "lookahead_ms": 0},
              "feature_code_sha256": sha256(Path(__file__).with_name("features.py")),
              "prepare_code_sha256": sha256(Path(__file__))}
    (args.output / "dataset.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
