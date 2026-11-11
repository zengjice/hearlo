#!/usr/bin/env python3
"""Train a linear head on frozen offline speech features; never a live model."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from model import LABELS
from native_render import assess, decisions, load_core, render_gain
from pretrained_features import digest, expand_probabilities, pair_labels


class LinearHead(nn.Module):
    def __init__(self, mean, std, num_classes=len(LABELS)):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.output = nn.Linear(len(mean), num_classes)

    def forward(self, x):
        return self.output((x - self.mean) / self.std)


def load_rows(data_path, features_path):
    manifest = json.loads((data_path / "dataset.json").read_text())
    cache = json.loads((features_path / "features.json").read_text())
    if digest(data_path / "dataset.json") != cache["dataset_sha256"]:
        raise ValueError("Dataset changed after feature extraction")
    records = {row["session"]: row for row in cache["sessions"]}
    result = {}
    for row in manifest["sessions"]:
        item = records[row["session"]]
        source = data_path / row["features_file"]
        features = features_path / item["features_file"]
        context = features_path / item["context_file"]
        if (digest(source) != row["features_sha256"] or digest(features) != item["features_sha256"]
                or digest(context) != item["context_sha256"]):
            raise ValueError("Labels, frozen features, or context coordinates changed")
        with np.load(source) as original:
            record = {"source": row, "features": np.load(features, mmap_mode="r"),
                      "labels": original["labels"], "normal": original["normal_mask"],
                      "uncertain": original["uncertain_mask"], "context_end": np.load(context)}
        record["targets"] = pair_labels(record["labels"])
        if len(record["features"]) != len(record["targets"]):
            raise ValueError("Feature/label alignment mismatch")
        result.setdefault(row["split"], []).append(record)
    return manifest, cache, result


def predict(head, features):
    with torch.inference_mode():
        return np.concatenate([head(torch.from_numpy(np.array(features[start:start + 8192]))).softmax(-1).numpy()
                               for start in range(0, len(features), 8192)])


def development_loss(head, rows, weights):
    total, denominator = 0.0, 0.0
    with torch.inference_mode():
        for row in rows:
            for start in range(0, len(row["features"]), 8192):
                x = torch.from_numpy(np.array(row["features"][start:start + 8192]))
                y = torch.from_numpy(row["targets"][start:start + 8192])
                total += nn.functional.cross_entropy(head(x), y, weight=weights,
                                                     ignore_index=-100, reduction="sum").item()
                denominator += weights[y[y >= 0]].sum().item()
    return total / denominator


def offline_report(head, row, thresholds, core, destination, classes=LABELS):
    probabilities = predict(head, row["features"])
    p = expand_probabilities(probabilities, len(row["labels"]))
    # Counterfactual availability deliberately removes the encoder's future wait.
    # This measures offline quality only and must never be used for latency claims.
    oracle_ready = (np.arange(len(p)) + 1) * .01
    required_context = np.repeat(row["context_end"], 2)[:len(p)]
    np.savez_compressed(destination, probabilities=p, required_source_context_end=required_context)
    valid = row["labels"] >= 0
    if p.shape[1] != len(classes) or np.any(row["labels"][valid] >= len(classes)):
        raise ValueError("Prediction classes and evaluation labels do not agree")
    confusion = np.bincount(row["labels"][valid] * len(classes) + p[valid].argmax(1),
                            minlength=len(classes) ** 2).reshape(len(classes), len(classes))
    results = []
    for threshold in thresholds:
        spans = decisions(p, oracle_ready, threshold)
        gain = render_gain(len(p) * 160, spans, core)
        metrics = assess(gain, row["labels"], row["source"]["events"], row["normal"], row["uncertain"])
        results.append({"threshold": threshold, **metrics})
        print(json.dumps({"offline_session": row["source"]["session"], "threshold": threshold,
                          "clean": metrics["provisionally_clean_effective_events"],
                          "normal_runs_per_hour": metrics["normal_speech_overlap_runs_per_hour"]}), flush=True)
    return {"session": row["source"]["session"], "split": row["source"]["split"],
            "scope": "OFFLINE quality reference with counterfactual immediate frame availability; NOT streaming",
            "predictions": str(destination), "predictions_sha256": digest(destination),
            "classes": list(classes), "frame_confusion": confusion.tolist(),
            "required_source_lookahead_ms_min_p50_p95_max":
                (np.percentile(required_context - oracle_ready, [0, 50, 95, 100]) * 1000).tolist(),
            "threshold_results": results}


def choose_candidate(candidates):
    choices = []
    for candidate in candidates:
        # This first experiment has one development session; do not pool unlike sessions implicitly.
        for metrics in candidate["report"]["threshold_results"]:
            if metrics["normal_speech_overlap_runs_per_hour"] <= 1:
                score = (metrics["provisionally_clean_effective_events"], -candidate["development_loss"],
                         metrics["threshold"])
                choices.append((score, candidate["epoch"], metrics["threshold"]))
    if not choices:
        return None
    _, epoch, threshold = max(choices)
    return {"epoch": epoch, "threshold": threshold, "constraint": "development normal-overlap proxy <=1/hour",
            "enabled": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".cache/acoustic-expanded-v3"))
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path("build/reports/distilhubert-frozen-plan.json"))
    parser.add_argument("--core", type=Path, default=Path("build/local/libHearloReplayCore.dylib"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; preserve the previous experiment")
    plan = json.loads(args.plan.read_text())
    if digest(args.data / "dataset.json") != plan["dataset_sha256"]:
        raise ValueError("Plan does not match the source dataset")
    torch.set_num_threads(2)
    config = plan["training"]
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    manifest, cache, rows = load_rows(args.data, args.features)
    resource = cache["resource"]
    if (resource["model"] != plan["model"] or resource["revision"] != plan["revision"]
            or resource["files"][plan.get("weights_file", "model.safetensors")]["sha256"] != plan["weights_sha256"]):
        raise ValueError("Pretrained weights differ from the frozen plan")
    if len(rows["development"]) != 1 or len(rows["pilot"]) != 1:
        raise ValueError("This experiment requires one development and one pilot session")
    all_features = np.concatenate([row["features"][row["targets"] >= 0] for row in rows["train"]])
    targets = np.concatenate([row["targets"][row["targets"] >= 0] for row in rows["train"]])
    mean = all_features.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(all_features.std(axis=0, dtype=np.float64), .1).astype(np.float32)
    head = LinearHead(mean, std)
    counts = np.bincount(targets, minlength=len(LABELS))
    weights = torch.from_numpy(np.minimum(4, np.sqrt(counts.max() / np.maximum(counts, 1))).astype(np.float32))
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    args.output.mkdir(parents=True)
    source_dir = args.output / "source"
    source_dir.mkdir()
    for name in ("train_pretrained.py", "pretrained_features.py", "model.py", "native_render.py"):
        (source_dir / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    history = []
    started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        losses = []
        for _ in range(config["steps_per_epoch"]):
            indices = rng.integers(len(targets), size=config["batch_frames"])
            x, y = torch.from_numpy(all_features[indices]), torch.from_numpy(targets[indices])
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(head(x), y, weight=weights)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "development_loss": development_loss(head, rows["development"], weights),
               "elapsed_seconds": time.perf_counter() - started}
        history.append(row)
        torch.save(head.state_dict(), args.output / f"head-epoch-{epoch}.pt")
        print(json.dumps(row), flush=True)
    del all_features
    core = load_core(args.core)
    candidates = []
    for candidate in sorted(history, key=lambda row: row["development_loss"])[:3]:
        epoch = candidate["epoch"]
        head.load_state_dict(torch.load(args.output / f"head-epoch-{epoch}.pt", weights_only=True))
        report = offline_report(head, rows["development"][0], plan["thresholds"], core,
                                args.output / f"development-epoch-{epoch}.npz")
        candidates.append({**candidate, "report": report})
    selected = choose_candidate(candidates)
    pilot = None
    diagnostic_epoch = None
    if selected is not None:
        head.load_state_dict(torch.load(args.output / f"head-epoch-{selected['epoch']}.pt", weights_only=True))
        pilot = offline_report(head, rows["pilot"][0], plan["thresholds"], core, args.output / "pilot.npz")
    elif plan.get("pilot_diagnostic_if_no_safe_point", False):
        diagnostic_epoch = min(history, key=lambda row: row["development_loss"])["epoch"]
        head.load_state_dict(torch.load(args.output / f"head-epoch-{diagnostic_epoch}.pt", weights_only=True))
        pilot = offline_report(head, rows["pilot"][0], plan["thresholds"], core, args.output / "pilot-diagnostic.npz")
    report = {"status": "offline_frozen_encoder_linear_probe_only", "classes": LABELS,
              "encoder_parameters": cache["parameters"], "trained_head_parameters": sum(p.numel() for p in head.parameters()),
              "training_class_frames_20ms": counts.tolist(), "class_weights": weights.tolist(),
              "classes_without_training_examples": [LABELS[i] for i, count in enumerate(counts) if count == 0],
              "history": history, "development_candidates": candidates, "selected": selected, "pilot": pilot,
              "diagnostic_epoch": diagnostic_epoch,
              "source_sha256": {str(path): digest(path) for path in
                  [args.plan, args.data / "dataset.json", args.features / "features.json", args.core,
                   *sorted(source_dir.iterdir()), *sorted(args.output.glob("head-epoch-*.pt"))]},
              "data_license": manifest["license"], "data_attribution": manifest["attribution"],
              "human_labels_verified": False, "chinese_quality_verified": False,
              "streaming_verified": False, "model_enabled": False, "mvp_acceptance_verified": False}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(args.output / "report.json"), "selected": selected}), flush=True)


if __name__ == "__main__":
    main()
