#!/usr/bin/env python3
"""Score every checkpoint in a fixed plan on development audio only."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from finetune_pretrained import extract_features
from native_render import load_core
from pretrained_features import digest, load_encoder, pair_labels, read_audio
from train_pretrained import LinearHead, development_loss, offline_report


def summarize(candidates, minimum_coverage, maximum_normal_runs_per_hour):
    points = []
    for candidate in candidates:
        for row in candidate["report"]["threshold_results"]:
            if row["long_label_events"] <= 0:
                raise ValueError("Event selection requires labeled long events")
            points.append({"epoch":candidate["epoch"],"threshold":row["threshold"],
                           "development_loss":candidate["development_loss"],
                           "long_events":row["long_label_events"],
                           "half_attenuated":row["events_with_half_attenuated"],
                           "clean_effective":row["provisionally_clean_effective_events"],
                           "coverage":row["provisionally_clean_effective_events"]/row["long_label_events"],
                           "normal_runs_per_hour":row["normal_speech_overlap_runs_per_hour"],
                           "normal_seconds":row["normal_speech_attenuated_seconds"]})
    eligible = [p for p in points if p["coverage"] >= minimum_coverage
                and p["normal_runs_per_hour"] <= maximum_normal_runs_per_hour]
    selected = max(eligible, key=lambda p:(p["coverage"],-p["normal_seconds"],
                   -p["development_loss"],p["threshold"],-p["epoch"])) if eligible else None
    frontier = [p for p in points if not any(
        q["coverage"] >= p["coverage"] and q["normal_runs_per_hour"] <= p["normal_runs_per_hour"]
        and (q["coverage"] > p["coverage"] or q["normal_runs_per_hour"] < p["normal_runs_per_hour"])
        for q in points)]
    return {"points":points,"jointly_eligible_count":len(eligible),"selected":selected,
            "frontier":sorted(frontier,key=lambda p:(p["normal_runs_per_hour"],p["epoch"],p["threshold"]))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; preserve historical results")
    plan = json.loads(args.plan.read_text())
    for path, expected in plan["source_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Planned input changed: {path}")
    training = json.loads(Path(plan["training_report"]).read_text())
    manifest = json.loads(Path(plan["dataset"]).read_text())
    cache = json.loads(Path(plan["features_manifest"]).read_text())
    initial = json.loads(Path(plan["initializer_report"]).read_text())
    entries = [r for r in manifest["sessions"] if r["split"] == "development"]
    if len(entries) != 1 or entries[0]["session"] != plan["session"]:
        raise ValueError("Plan must identify the single development session")
    source = entries[0]
    cache_row = next(r for r in cache["sessions"] if r["session"] == source["session"])
    label_path = Path(plan["dataset"]).parent/source["features_file"]
    context_path = Path(plan["features_manifest"]).parent/cache_row["context_file"]
    if digest(label_path) != source["features_sha256"] or digest(context_path) != cache_row["context_sha256"]:
        raise ValueError("Labels or context changed")
    if digest(plan["audio"]) != source["sha256"]:
        raise ValueError("Development waveform changed")
    with np.load(label_path) as data:
        row = {"source":source,"labels":data["labels"],"normal":data["normal_mask"],
               "uncertain":data["uncertain_mask"],"context_end":np.load(context_path)}
    row["targets"] = pair_labels(row["labels"])
    if len(row["targets"]) != len(row["context_end"]):
        raise ValueError("Context/target frame mismatch")
    if plan["epochs"] != [r["epoch"] for r in training["history"]]:
        raise ValueError("This audit must include every saved training epoch in order")
    if plan["thresholds"] != training["plan"]["thresholds"]:
        raise ValueError("This audit does not change the threshold scan")
    torch.set_num_threads(2)
    encoder, processor, resource = load_encoder(Path(plan["model"]),plan["device"])
    if processor.do_normalize or resource != training["resource"] or resource != cache["resource"]:
        raise ValueError("Encoder resource or preprocessing mismatch")
    encoder.config.apply_spec_augment = training["encoder_training_config"]["apply_spec_augment"]
    audio = read_audio(plan["audio"])
    core = load_core(Path(plan["core"]))
    weights = torch.tensor(initial["class_weights"],dtype=torch.float32)
    old = {r["epoch"]:r["report"] for r in training["development_candidates"]}
    args.output.mkdir(parents=True)
    sources = args.output/"source"
    sources.mkdir()
    for name in (Path(__file__).name,"finetune_pretrained.py","pretrained_features.py",
                 "train_pretrained.py","model.py","native_render.py"):
        (sources/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    candidates, reproduced = [], []
    for record in training["history"]:
        epoch = record["epoch"]
        if digest(record["checkpoint"]) != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {epoch}")
        print(json.dumps({"starting_epoch":epoch}),flush=True)
        started = time.perf_counter()
        checkpoint = torch.load(record["checkpoint"],weights_only=True)
        encoder.load_state_dict(checkpoint["encoder"],strict=True)
        head = LinearHead(checkpoint["head"]["mean"],checkpoint["head"]["std"])
        head.load_state_dict(checkpoint["head"],strict=True)
        del checkpoint
        extracted = extract_features(encoder,row,audio,plan["device"])
        loss = development_loss(head.eval(),[extracted],weights)
        if not math.isclose(loss,record["development_loss"],abs_tol=1e-8,rel_tol=1e-6):
            raise ValueError(f"Development loss did not reproduce: {epoch}: {loss}")
        report = offline_report(head,extracted,plan["thresholds"],core,
                                args.output/f"development-epoch-{epoch}.npz")
        if epoch in old:
            saved = old[epoch]
            with np.load(report["predictions"]) as a, np.load(saved["predictions"]) as b:
                if a.files != b.files or any(not np.array_equal(a[k],b[k]) for k in a.files):
                    raise ValueError(f"Historical probabilities did not reproduce: {epoch}")
            for key in ("frame_confusion","required_source_lookahead_ms_min_p50_p95_max","threshold_results"):
                if report[key] != saved[key]:
                    raise ValueError(f"Historical scoring did not reproduce: {epoch}: {key}")
            reproduced.append(epoch)
        candidate = {**record,"recomputed_development_loss":loss,"report":report}
        candidates.append(candidate)
        (args.output/f"epoch-{epoch}.json").write_text(json.dumps(candidate,indent=2)+"\n")
        print(json.dumps({"completed_epoch":epoch,"seconds":time.perf_counter()-started,
                          "historical_scores_exact":epoch in reproduced}),flush=True)
        del extracted
    summary = summarize(candidates,plan["minimum_coverage"],plan["maximum_normal_runs_per_hour"])
    result = {"scope":"Development-only audit of all saved offline checkpoints; weak-label proxies, not streaming or acceptance.",
              "plan":plan,"candidates":candidates,**summary,"historical_epochs_exactly_reproduced":reproduced,
              "source_sha256":{**plan["source_sha256"],str(args.plan):digest(args.plan),
                               **{str(p):digest(p) for p in sorted(sources.iterdir())}},
              "pilot_evaluated":False,"human_labels_verified":False,"streaming_verified":False,
              "model_enabled":False,"mvp_acceptance_verified":False}
    (args.output/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"report":str(args.output/"report.json"),"points":len(summary["points"]),
                      "jointly_eligible":summary["jointly_eligible_count"],"selected":summary["selected"]}),flush=True)


if __name__ == "__main__":
    main()
