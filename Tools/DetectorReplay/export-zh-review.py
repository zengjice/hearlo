#!/usr/bin/env python3
"""Export licensed Mandarin context clips with blank manual-review fields."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import unicodedata
import wave

from alimeeting import candidate_occurrences, parse_textgrid
from review_schema import immutable_digest


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evenly(rows, count):
    if len(rows) <= count:
        return rows
    return [rows[i * len(rows) // count] for i in range(count)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/baseline/alimeeting"))
    parser.add_argument("--audit", type=Path, default=Path("build/reports/alimeeting-label-audit.json"))
    parser.add_argument("--output", type=Path, default=Path("build/review/mandarin-pilot"))
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Review directory already exists; use a new --output to preserve manual edits")
    manifest_path = Path(__file__).with_name("alimeeting-resources.json")
    manifest = json.loads(manifest_path.read_text())
    audit = json.loads(args.audit.read_text())
    if audit["manifest_sha256"] != digest(manifest_path):
        raise ValueError("Resource manifest changed after annotation audit")
    selected = []
    for recording in audit["recordings"]:
        if not recording["audio_available"]:
            continue
        stem = recording["recording"]
        audio = args.cache / recording["audio"]["name"]
        annotation = args.cache / "annotations" / (stem + ".TextGrid")
        if digest(audio) != recording["audio"]["sha256"] or digest(annotation) != recording["annotation_sha256"]:
            raise ValueError(f"Source changed: {stem}")
        intervals = parse_textgrid(annotation.read_bytes())["intervals"]
        filler, lexical, feedback = [], [], []
        for interval in intervals:
            candidates = candidate_occurrences(interval)
            if any(c["candidate_kind"] == "lexical_homograph_candidate" for c in candidates):
                lexical.append(interval)
            elif candidates and interval["end"] - interval["start"] <= 20:
                filler.append(interval)
            normalized = "".join(c for c in interval["text"] if not c.isspace() and not unicodedata.category(c).startswith("P"))
            if normalized in {"嗯", "嗯嗯", "嗯对", "嗯嗯对", "对", "对对", "对对对", "啊对"}:
                feedback.append(interval)
        for reason, pool, count in (("filler_candidate", filler, 4), ("lexical_homograph_candidate", lexical, 6),
                                    ("backchannel_or_agreement_candidate", feedback, 3)):
            for interval in evenly(pool, count):
                selected.append((recording, interval, reason))
    if not selected:
        raise ValueError("No review contexts available")
    args.output.mkdir(parents=True)
    rows, clips = [], []
    for number, (recording, interval, reason) in enumerate(selected, 1):
        audio = args.cache / recording["audio"]["name"]
        stem = recording["recording"]
        clip_name = f"{number:03d}-{stem}.wav"
        with wave.open(str(audio)) as source:
            rate = source.getframerate()
            first = max(0, int((interval["start"] - 1) * rate))
            last = min(source.getnframes(), round((interval["end"] + 1) * rate))
            source.setpos(first)
            pcm = source.readframes(last - first)
            if len(pcm) != (last - first) * source.getnchannels() * source.getsampwidth():
                raise ValueError("Truncated source clip")
            with wave.open(str(args.output / clip_name), "wb") as target:
                target.setparams(source.getparams())
                target.writeframes(pcm)
        clip = {"file": clip_name, "recording": stem, "speaker": recording["speaker"],
                "clip_start": first / rate, "clip_end": last / rate, "selection_reason": reason,
                "interval_index": interval["index"], "source_sha256": recording["audio"]["sha256"],
                "sha256": digest(args.output / clip_name)}
        clips.append(clip)
        candidates = candidate_occurrences(interval) or [{"character": "", "character_offset": "", "candidate_kind": reason}]
        for candidate in candidates:
            rows.append({"candidate_id": f"{stem}.{interval['index']}.{candidate['character_offset']}",
                         "clip": clip_name, "recording": stem, "speaker": recording["speaker"],
                         "clip_start": clip["clip_start"], "clip_end": clip["clip_end"],
                         "utterance_start": interval["start"], "utterance_end": interval["end"],
                         "text": interval["text"], "character": candidate["character"],
                         "character_offset": candidate["character_offset"], "candidate_kind": candidate["candidate_kind"],
                         "reviewed_usage": "", "reviewed_start": "", "reviewed_end": "", "overlap": "",
                         "reviewer": "", "notes": ""})
    with (args.output / "review.csv").open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance = {"license": manifest["license"], "license_source": manifest["license_source"],
                  "attribution": manifest["attribution"], "archive": manifest["archive"],
                  "catalog_url": manifest["catalog_url"], "manifest_sha256": digest(manifest_path),
                  "audit_sha256": digest(args.audit), "exporter_sha256": digest(Path(__file__)),
                  "clips": clips, "review_rows": len(rows), "manual_review_complete": False,
                  "immutable_rows_sha256": immutable_digest(rows),
                  "scope": "Selected annotation contexts for error analysis; not a blinded or representative evaluation set"}
    (args.output / "source.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    (args.output / "README.md").write_text(
        "# 中文候选复核\n\n"
        f"包含 {len(clips)} 段公开录音、{len(rows)} 条待复核记录。导出时人工复核数为 0。\n\n"
        "来源：Alibaba Group, AliMeeting Corpus；[原始分发与许可](https://www.openslr.org/119/)，"
        "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。音频仅裁剪，保持原采样率、位深及样本值。"
        "本目录的派生片段与标注材料按 CC BY-SA 4.0 保留署名与许可。下载路径和摘要见 source.json。\n\n"
        "逐段听取原声上下文，并在 review.csv 填写：\n\n"
        "- reviewed_usage：filler / semantic / backchannel / non_target / uncertain。\n"
        "- reviewed_start、reviewed_end：目标声音在原始录音中的秒数；不能直接复制整句起止时间。"
        "片段内时间加 clip_start 可换算成原始坐标。filler、semantic 必须填写两端边界；"
        "无法确认边界时将 reviewed_usage 设为 uncertain，边界留空并写明原因。\n"
        "- overlap：yes / no / uncertain；reviewer 必填，notes 用于说明疑点。\n\n"
        "呃/额只是文本候选；金额、营业额等具有正常语义，嗯/对可能承担回应功能。"
        "候选分类不等于已验证标签。同一片段可能有多个字符候选，需要分别复核。\n\n"
        "TextGrid 仅提供句级区间，不代表填充音边界；没有转写目标字也不能证明音频中没有填充音。"
        "本批材料按错误分析需要选择，不能据此计算覆盖率或误伤率。空白不会被视为通过，"
        "导出工具不会覆盖已有目录。只编辑复核字段，其余来源列保持不变。\n\n"
        "填写后在项目根目录运行 `python3 Tools/DetectorReplay/import-zh-review.py`。"
        "导入校验不修改 CSV；复核字段全部空白的行仍保持待定。填写不完整或坐标越界会报错，"
        "uncertain 行不会进入填充音训练候选。\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "clips": len(clips), "review_rows": len(rows),
                      "reviewed": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
