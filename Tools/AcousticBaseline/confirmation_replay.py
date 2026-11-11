#!/usr/bin/env python3
"""Development-only persistence study using existing probabilities and gain DSP."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from features import HOP
from native_render import assess, decisions, load_core, render_gain


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def confirmed_decisions(probabilities, available_at, threshold, confirmation_frames=3):
    if not isinstance(confirmation_frames,int) or confirmation_frames < 3:
        raise ValueError("Confirmation must be an integer of at least three 10ms frames")
    spans = decisions(probabilities,available_at,threshold,buffer_ms=100)
    if confirmation_frames == 3:
        return spans
    indices = np.arange(len(probabilities))
    winners = probabilities.argmax(axis=1)
    positive = (winners>=2) & (probabilities[indices,winners]>=threshold)
    # Prefix maximum only uses past decisions; later probabilities cannot revise a span.
    last_negative = np.maximum.accumulate(np.where(positive,-1,indices))
    streak = indices-last_negative
    return [s for s in spans if streak[s["end"]//HOP-1] >= confirmation_frames]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; preserve historical results")
    plan = json.loads(args.plan.read_text())
    for source, expected in plan["source_sha256"].items():
        if digest(source) != expected:
            raise ValueError(f"Planned source changed: {source}")
    baseline = json.loads(Path(plan["baseline_report"]).read_text())
    manifest = json.loads(Path(plan["dataset"]).read_text())
    source = next(r for r in manifest["sessions"] if r["session"] == plan["session"])
    if source["split"] != "development":
        raise ValueError("Persistence selection is development-only")
    label_path = Path(plan["dataset"]).parent/source["features_file"]
    if digest(label_path) != source["features_sha256"]:
        raise ValueError("Source labels changed")
    with np.load(label_path) as labels:
        truth, normal, uncertain = labels["labels"],labels["normal_mask"],labels["uncertain_mask"]
    available = (np.arange(len(truth))+1)*.01
    core = load_core(Path(plan["core"]))
    args.output.mkdir(parents=True)
    source_dir = args.output/"source"
    source_dir.mkdir()
    for name in (Path(__file__).name,"native_render.py","features.py"):
        (source_dir/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    rows, reproduced = [], []
    for epoch in plan["epochs"]:
        candidate = next(c for c in baseline["candidates"] if c["epoch"] == epoch)
        parent = candidate["report"]
        if parent["session"] != source["session"] or digest(parent["predictions"]) != parent["predictions_sha256"]:
            raise ValueError("Prediction provenance differs from the planned development session")
        with np.load(parent["predictions"]) as saved:
            probabilities = saved["probabilities"]
        if probabilities.shape != (len(truth),5) or not np.isfinite(probabilities).all():
            raise ValueError("Invalid probability grid")
        for frames in plan["confirmation_frames"]:
            for threshold in plan["thresholds"]:
                spans = confirmed_decisions(probabilities,available,threshold,frames)
                gain = render_gain(len(truth)*HOP,spans,core,delay_ms=100)
                metrics = assess(gain,truth,source["events"],normal,uncertain)
                if frames == 3:
                    old = next(r for r in parent["threshold_results"] if r["threshold"] == threshold)
                    if {"threshold":threshold,**metrics} != old:
                        raise ValueError(f"Historical gain scores changed: {epoch}/{threshold}")
                    reproduced.append([epoch,threshold])
                row = {"epoch":epoch,"confirmation_frames":frames,"confirmation_ms":frames*10,
                       "threshold":threshold,"submitted_spans":len(spans),**metrics}
                rows.append(row)
                print(json.dumps({k:row[k] for k in ["epoch","confirmation_ms","threshold",
                    "provisionally_clean_effective_events","normal_speech_overlap_runs_per_hour"]}),flush=True)
            (args.output/f"epoch-{epoch}-confirmation-{frames*10}ms.json").write_text(
                json.dumps(rows[-len(plan["thresholds"]):],indent=2)+"\n")
    eligible = [r for r in rows if r["provisional_long_event_coverage"] >= plan["minimum_coverage"]
                and r["normal_speech_overlap_runs_per_hour"] <= plan["maximum_normal_runs_per_hour"]]
    selected = max(eligible,key=lambda r:(r["provisional_long_event_coverage"],
        -r["normal_speech_attenuated_seconds"],-r["confirmation_frames"],r["threshold"],-r["epoch"])) if eligible else None
    selected = {k:selected[k] for k in ("epoch","confirmation_frames","threshold")} if selected else None
    result = {"scope":"Development persistence diagnostic; seconds of model future context removed counterfactually, not live quality.",
              "plan":plan,"results":rows,"jointly_eligible_count":len(eligible),"selected":selected,
              "default_scores_exactly_reproduced":reproduced,
              "source_sha256":{**plan["source_sha256"],str(args.plan):digest(args.plan),
                               **{str(p):digest(p) for p in source_dir.iterdir()}},
              "data_license":manifest["license"],"data_attribution":manifest["attribution"],
              "model_resource_manifest":plan["model_resource_manifest"],
              "pilot_evaluated":False,"human_labels_verified":False,"streaming_verified":False,
              "model_enabled":False,"mvp_acceptance_verified":False}
    (args.output/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"report":str(args.output/"report.json"),"combinations":len(rows),
                      "selected":selected}),flush=True)


if __name__ == "__main__":
    main()
