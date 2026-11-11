#!/usr/bin/env python3
"""Controlled offline heads: subtype competition versus filler/protection and hard negatives."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from model import LABELS
from native_render import intervals, load_core
from pretrained_features import digest
from train_pretrained import LinearHead, choose_candidate, development_loss, load_rows, offline_report, predict

FILLER_CLASSES = ["normal_speech", "non_speech_or_uncertain", "filler"]


def merge_targets(labels):
    return np.where(labels >= 2, 2, labels)


def merged_row(row):
    return {**row, "labels": merge_targets(row["labels"]), "targets": merge_targets(row["targets"])}


def hard_normal_mask(row, probabilities, config):
    if row["source"]["split"] != "train":
        raise ValueError("Hard-negative mining is restricted to the training split")
    eligible = (row["labels"] == 0) & row["normal"] & ~row["uncertain"]
    margin_frames = int(np.ceil(config["exclude_target_margin_ms"] / 10))
    for event in row["source"]["events"]:
        left = max(0, int(np.floor(event["start"] * 100)) - margin_frames)
        right = min(len(eligible), int(np.ceil(event["end"] * 100)) + margin_frames)
        eligible[left:right] = False
    paired = np.zeros(len(row["targets"]), dtype=bool)
    pairs = len(eligible) // 2
    paired[:pairs] = eligible[:pairs * 2].reshape(-1, 2).all(axis=1)
    candidate = paired & (row["targets"] == 0) & (probabilities.argmax(1) >= 2)
    candidate &= probabilities.max(1) >= config["min_probability"]
    result = np.zeros_like(candidate)
    for start, end in intervals(candidate):
        if end - start >= config["min_run_frames_20ms"]:
            result[start:end] = True
    return result


def protected_loss(logits, labels, class_weights, hard_mask, multiplier):
    importance = 1 + hard_mask.to(logits.dtype) * (multiplier - 1)
    losses = F.cross_entropy(logits, labels, weight=class_weights, reduction="none")
    return (losses * importance).sum() / (class_weights[labels] * importance).sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=Path("Tools/AcousticBaseline/distilhubert-safety-head-plan.json"))
    parser.add_argument("--data", type=Path, default=Path(".cache/acoustic-expanded-v3"))
    parser.add_argument("--features", type=Path, default=Path(".cache/distilhubert-finetuned-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--core", type=Path, default=Path("build/local/libHearloReplayCore.dylib"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; preserve the previous experiment")
    plan = json.loads(args.plan.read_text())
    if digest(args.data / "dataset.json") != plan["dataset_sha256"]:
        raise ValueError("Dataset changed since planning")
    torch.set_num_threads(2)
    manifest, cache, rows = load_rows(args.data, args.features)
    if cache["encoder_checkpoint_sha256"] != plan["encoder_checkpoint_sha256"]:
        raise ValueError("Unexpected frozen encoder features")
    checkpoint = Path(plan["mining_head_checkpoint"])
    if digest(checkpoint) != plan["mining_head_checkpoint_sha256"]:
        raise ValueError("Mining classifier checkpoint changed")
    state = torch.load(checkpoint, weights_only=True)["head"]
    teacher = LinearHead(state["mean"], state["std"])
    teacher.load_state_dict(state)
    teacher.eval()
    if len(rows["development"]) != 1 or len(rows["pilot"]) != 1:
        raise ValueError("This experiment requires one development and one pilot session")
    args.output.mkdir(parents=True)
    source_dir = args.output / "source"
    source_dir.mkdir()
    for name in ["train_safety_heads.py", "train_pretrained.py", "pretrained_features.py", "model.py", "native_render.py"]:
        (source_dir / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    hard_masks, mining = [], []
    for row in rows["train"]:
        mask = hard_normal_mask(row, predict(teacher, row["features"]), plan["hard_normal"])
        hard_masks.append(mask)
        path = args.output / f"hard-normal-{row['source']['session']}.npy"
        np.save(path, np.flatnonzero(mask))
        record = {"session": row["source"]["session"], "split": "train", "frames_20ms": int(mask.sum()),
                  "indices": str(path), "indices_sha256": digest(path)}
        mining.append(record)
        print(json.dumps({"mined": record}), flush=True)
    xs = np.concatenate([row["features"][row["targets"] >= 0] for row in rows["train"]])
    ys = np.concatenate([row["targets"][row["targets"] >= 0] for row in rows["train"]])
    hard = np.concatenate([mask[row["targets"] >= 0] for row, mask in zip(rows["train"], hard_masks)])
    assert not np.any(hard & (ys != 0))
    mean = xs.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(xs.std(axis=0, dtype=np.float64), .1).astype(np.float32)
    counts = np.bincount(ys, minlength=len(LABELS))
    weights5 = np.minimum(4, np.sqrt(counts.max() / np.maximum(counts, 1))).astype(np.float32)
    weights5[2:] = 4
    core = load_core(args.core)
    results = []
    config = plan["training"]
    for arm in plan["arms"]:
        is_three = arm != "five_class_uniform"
        classes = FILLER_CLASSES if is_three else LABELS
        target = merge_targets(ys) if is_three else ys
        weights = torch.from_numpy(weights5[:3].copy() if is_three else weights5.copy())
        multiplier = plan["hard_normal"]["loss_multiplier"] if arm == "three_class_hard_normal" else 1
        arm_rows = {split: [merged_row(row) for row in entries] if is_three else entries
                    for split, entries in rows.items()}
        directory = args.output / arm
        directory.mkdir()
        torch.manual_seed(config["seed"])
        rng = np.random.default_rng(config["seed"])
        head = LinearHead(mean, std, num_classes=len(classes))
        optimizer = torch.optim.AdamW(head.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        history = []
        sampled = hashlib.sha256()
        sampled_hard_count = 0
        started = time.perf_counter()
        for epoch in range(1, config["epochs"] + 1):
            losses = []
            for _ in range(config["steps_per_epoch"]):
                indices = rng.integers(len(target), size=config["batch_frames"])
                sampled.update(indices.astype("<i8").tobytes())
                sampled_hard_count += int(hard[indices].sum())
                optimizer.zero_grad(set_to_none=True)
                logits = head(torch.from_numpy(xs[indices]))
                loss = protected_loss(logits, torch.from_numpy(target[indices]), weights,
                                      torch.from_numpy(hard[indices]), multiplier)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            record = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                      "development_loss": development_loss(head, arm_rows["development"], weights),
                      "elapsed_seconds": time.perf_counter() - started}
            history.append(record)
            torch.save(head.state_dict(), directory / f"head-epoch-{epoch}.pt")
            if epoch % 10 == 0:
                print(json.dumps({"arm": arm, **record}), flush=True)
        candidates = []
        for candidate in sorted(history, key=lambda item: item["development_loss"])[:3]:
            head.load_state_dict(torch.load(directory / f"head-epoch-{candidate['epoch']}.pt", weights_only=True))
            report = offline_report(head, arm_rows["development"][0], plan["thresholds"], core,
                                    directory / f"development-epoch-{candidate['epoch']}.npz", classes=classes)
            candidates.append({**candidate, "report": report})
        selected = choose_candidate(candidates)
        diagnostic_epoch = selected["epoch"] if selected else min(history, key=lambda item: item["development_loss"])["epoch"]
        result = {"arm": arm, "classes": classes, "history": history, "development_candidates": candidates,
                  "selected_operating_point": selected, "diagnostic_epoch": diagnostic_epoch,
                  "class_weights": weights.tolist(), "hard_normal_multiplier": multiplier,
                  "sample_sequence_sha256": sampled.hexdigest(), "sampled_hard_frames": sampled_hard_count,
                  "model_enabled": False}
        results.append(result)
        (directory / "development.json").write_text(json.dumps(result, indent=2) + "\n")
    assert len({row["sample_sequence_sha256"] for row in results}) == 1
    for result in results:
        directory = args.output / result["arm"]
        state = torch.load(directory / f"head-epoch-{result['diagnostic_epoch']}.pt", weights_only=True)
        head = LinearHead(state["mean"], state["std"], num_classes=len(result["classes"]))
        head.load_state_dict(state)
        row = merged_row(rows["pilot"][0]) if len(result["classes"]) == 3 else rows["pilot"][0]
        result["pilot"] = offline_report(head, row, plan["thresholds"], core, directory / "pilot.npz", classes=result["classes"])
    tracked = [args.plan, args.data / "dataset.json", args.features / "features.json", checkpoint,
               args.core, *sorted(source_dir.iterdir()), *sorted(args.output.glob("*/head-epoch-*.pt"))]
    report = {"status": "offline_safety_head_ablation_only", "plan": plan, "mining": mining, "arms": results,
              "training_class_counts_5way": counts.tolist(), "training_hard_frames": int(hard.sum()),
              "source_sha256": {str(path): digest(path) for path in tracked},
              "data_license": manifest["license"], "data_attribution": manifest["attribution"],
              "human_labels_verified": False, "chinese_quality_verified": False, "streaming_verified": False,
              "model_enabled": False, "mvp_acceptance_verified": False}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(args.output / "report.json"), "training_hard_frames": int(hard.sum())}), flush=True)


if __name__ == "__main__":
    main()
