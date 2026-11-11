#!/usr/bin/env python3
"""Export licensed public A/B clips for annotation review; never reads live audio."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import wave

import numpy as np
from features import HOP, SAMPLE_RATE
from native_render import decisions, intervals, render_gain


def write_wave(path, audio):
    pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(SAMPLE_RATE)
        destination.writeframes(pcm.tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=Path("build/reports/acoustic-development.json"))
    parser.add_argument("--data", type=Path, default=Path(".cache/acoustic"))
    parser.add_argument("--audio", type=Path, default=Path(".cache/baseline"))
    parser.add_argument("--output", type=Path, default=Path("build/review/acoustic-en-pilot"))
    parser.add_argument("--threshold", type=float, default=.9)
    parser.add_argument("--per-kind", type=int, default=12)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1 or not 1 <= args.per_kind <= 100:
        parser.error("Invalid threshold or review count")
    if args.output.exists():
        raise FileExistsError("Choose a new output directory to preserve existing reviewer edits")
    report = json.loads(args.report.read_text())
    data_path = args.data / "dataset.json"
    if hashlib.sha256(data_path.read_bytes()).hexdigest() != report["dataset_sha256"]:
        raise ValueError("Dataset has changed since replay")
    manifest = json.loads(data_path.read_text())
    args.output.mkdir(parents=True)
    worksheet = []
    for replay in report["reports"]:
        row = next(r for r in manifest["sessions"] if r["session"] == replay["session"])
        prediction_path = Path(replay["predictions"])
        if hashlib.sha256(prediction_path.read_bytes()).hexdigest() != replay["predictions_sha256"]:
            raise ValueError("Prediction digest mismatch")
        with np.load(prediction_path) as predictions:
            spans = decisions(predictions["probabilities"], predictions["available_at"], args.threshold)
            frame_count = len(predictions["probabilities"]) * HOP
        gain = render_gain(frame_count, spans)
        with np.load(args.data / row["features_file"]) as labels:
            normal = np.repeat(labels["normal_mask"], HOP)[:frame_count]
        source_path = args.audio / f"{row['session']}.Mix-Headset.wav"
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Source audio digest mismatch")
        with wave.open(str(source_path)) as source:
            audio = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768
        targets = [e for e in row["events"] if e["end"] <= frame_count / SAMPLE_RATE and e["end"] - e["start"] >= .3]
        targets.sort(key=lambda event: event["end"] - event["start"], reverse=True)
        candidates = [{"kind": "provisional_filler", "label": e["keyword"], "start": e["start"], "end": e["end"]}
                      for e in targets[:args.per_kind]]
        risks = [(a, b) for a, b in intervals(normal & (gain <= 10 ** (-6 / 20))) if b - a >= HOP]
        risks.sort(key=lambda pair: pair[1] - pair[0], reverse=True)
        candidates += [{"kind": "normal_speech_attenuation_candidate", "label": "", "start": a / SAMPLE_RATE, "end": b / SAMPLE_RATE}
                       for a, b in risks[:args.per_kind]]
        for index, candidate in enumerate(candidates):
            key = f"{row['session']}-{index + 1:03d}"
            start = max(0, round((candidate["start"] - 1.5) * SAMPLE_RATE))
            end = min(frame_count, round((candidate["end"] + 1.5) * SAMPLE_RATE))
            original = args.output / f"{key}-original.wav"
            processed = args.output / f"{key}-processed.wav"
            write_wave(original, audio[start:end])
            write_wave(processed, audio[start:end] * gain[start:end])
            worksheet.append({"id": key, "session": row["session"], **candidate,
                              "clip_start": start / SAMPLE_RATE, "clip_end": end / SAMPLE_RATE,
                              "original_wav": original.name, "processed_wav": processed.name,
                              "review_start": "", "review_end": "", "review_filler_usage": "",
                              "review_overlap": "", "review_audible_damage": "", "notes": ""})
    if not worksheet:
        raise RuntimeError("No review candidates")
    with (args.output / "review.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(worksheet[0]))
        writer.writeheader()
        writer.writerows(worksheet)
    metadata = {"attribution": "AMI Consortium, AMI Meeting Corpus",
                "license": "CC-BY-4.0", "source": "https://groups.inf.ed.ac.uk/ami/corpus/",
                "changes": "Public source excerpts; processed copies apply native Hearlo gain without deleting samples",
                "report_sha256": hashlib.sha256(args.report.read_bytes()).hexdigest(),
                "model_sha256": report["model_sha256"], "threshold": args.threshold,
                "clip_pairs": len(worksheet), "selection": "Longest provisional fillers and longest normal-speech attenuation candidates",
                "selection_is_representative": False, "labels_manually_reviewed": False,
                "clip_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.glob("*.wav")}}
    (args.output / "source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output / "LICENCE.txt").write_bytes((args.audio / "AMI-LICENCE.txt").read_bytes())
    (args.output / "README.md").write_text(
        "# AMI 标签与听感复核\n\n"
        "这些片段来自有许可的公开 AMI 语料，不含用户会议。先听 original 标注，再对比 processed 检查正常内容是否受损。\n\n"
        "在 review.csv 中填写 review_start/review_end（原始整场音频的秒数）、review_filler_usage、review_overlap、review_audible_damage 和 notes。"
        "片段局部时间加 clip_start 即为整场时间。未填写的行保持未复核；不要将默认标签当成人工判断。\n\n"
        "片段按错误分析目的挑选，不能代表总体覆盖率或误伤率。正式盲听验收尚待组织。\n\n"
        "署名：AMI Consortium，AMI Meeting Corpus，CC BY 4.0。完整来源和处理方式见 source.json，许可见 LICENCE.txt。\n")
    print(json.dumps({"review": str(args.output), "clip_pairs": len(worksheet), "reviewed": False}))


if __name__ == "__main__":
    main()
