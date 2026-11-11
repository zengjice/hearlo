#!/usr/bin/env python3
"""Adapt pretrained contextual layers; offline research, never live filtering."""

import argparse
import hashlib
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch

from pretrained_features import CONTEXT, STRIDE, digest, input_window, load_encoder, read_audio, windows
from train_pretrained import LinearHead, choose_candidate, development_loss, load_rows, offline_report
from native_render import load_core


def train_contextual_layers(encoder):
    encoder.requires_grad_(False)
    encoder.feature_projection.requires_grad_(True)
    encoder.encoder.requires_grad_(True)
    encoder.train()
    # The upstream convolution module enables input gradients in train mode.
    # eval() avoids that graph as well as keeping these frozen layers unchanged.
    encoder.feature_extractor.eval()


def eligible_windows(rows, audio):
    result = []
    for index, row in enumerate(rows):
        for start, end, left, right in windows(len(row["targets"])):
            if end - start != 200 or right - left != 300 or start - left != CONTEXT:
                continue
            if (right - 1) * STRIDE + 400 > len(audio[index]):
                continue
            if np.count_nonzero(row["targets"][start:end] >= 0) >= 100:
                result.append((index, start, end, left, right))
    if not result:
        raise ValueError("No full, sufficiently labeled training windows")
    return result


def extract_features(encoder, row, audio, device):
    encoder.eval()
    features = np.empty((len(row["targets"]), 768), dtype=np.float32)
    with torch.inference_mode():
        for start, end, left, right in windows(len(features)):
            x = torch.from_numpy(input_window(audio, left, right))[None].to(device)
            values = encoder(x).last_hidden_state[0, start - left:end - left].cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite encoder output")
            features[start:end] = values
    return {**row, "features": features}


def cpu_state(module):
    return {name: value.detach().cpu() for name, value in module.state_dict().items()}


def cpu_head(head):
    state = cpu_state(head)
    result = LinearHead(state["mean"], state["std"])
    result.load_state_dict(state)
    return result.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=Path("Tools/AcousticBaseline/distilhubert-finetune-plan.json"))
    parser.add_argument("--model", type=Path, default=Path(".cache/pretrained/distilhubert"))
    parser.add_argument("--head", type=Path, default=Path("build/models/distilhubert-head-convergence-v1"))
    parser.add_argument("--data", type=Path, default=Path(".cache/acoustic-expanded-v3"))
    parser.add_argument("--features", type=Path, default=Path(".cache/distilhubert-frozen-v1"))
    parser.add_argument("--audio", type=Path, default=Path(".cache/baseline"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--core", type=Path, default=Path("build/local/libHearloReplayCore.dylib"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; preserve the previous experiment")
    plan = json.loads(args.plan.read_text())
    if (plan["central_frames"], plan["context_frames"]) != (200, CONTEXT):
        raise ValueError("Plan differs from the fixed extraction geometry")
    if digest(args.data / "dataset.json") != plan["dataset_sha256"]:
        raise ValueError("Data differs from the experiment plan")
    torch.set_num_threads(2)
    torch.manual_seed(plan["seed"])
    rng = np.random.default_rng(plan["seed"])
    device = plan["device"]
    encoder, processor, resource = load_encoder(args.model, device)
    if resource["files"][plan.get("weights_file", "model.safetensors")]["sha256"] != plan["weights_sha256"]:
        raise ValueError("Unexpected pretrained checkpoint")
    if "apply_spec_augment" in plan:
        encoder.config.apply_spec_augment = plan["apply_spec_augment"]
    if processor.do_normalize or encoder.config.apply_spec_augment:
        raise ValueError("This experiment requires unnormalized PCM and disabled spec augment")
    if "initial_head_report_sha256" in plan and digest(args.head / "report.json") != plan["initial_head_report_sha256"]:
        raise ValueError("Initializer report differs from the experiment plan")
    initializer = json.loads((args.head / "report.json").read_text())
    initial_epoch = min(initializer["history"], key=lambda r: r["development_loss"])["epoch"]
    initial_path = args.head / f"head-epoch-{initial_epoch}.pt"
    if digest(initial_path) != initializer["source_sha256"][str(initial_path)]:
        raise ValueError("Initializer checkpoint changed")
    state = torch.load(initial_path, weights_only=True)
    head = LinearHead(state["mean"], state["std"])
    head.load_state_dict(state)
    head.to(device)
    manifest, cache, rows = load_rows(args.data, args.features)
    if cache["resource"] != resource:
        raise ValueError("Frozen features and trainable encoder use different resources")
    if initializer["source_sha256"][str(args.features / "features.json")] != digest(args.features / "features.json"):
        raise ValueError("Initializer and finetuning use different feature caches")
    if len(rows["development"]) != 1 or len(rows["pilot"]) != 1:
        raise ValueError("Expected one development and one pilot session")
    audio = {}
    for split, entries in rows.items():
        audio[split] = []
        for row in entries:
            path = args.audio / f"{row['source']['session']}.Mix-Headset.wav"
            if digest(path) != row["source"]["sha256"]:
                raise ValueError("Source audio changed")
            audio[split].append(read_audio(path))
    eligible = eligible_windows(rows["train"], audio["train"])
    train_contextual_layers(encoder)
    parameters = [p for p in encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": parameters, "lr": plan["encoder_lr"]},
        {"params": head.parameters(), "lr": plan["head_lr"]}], weight_decay=plan["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=plan["lr_factor"], patience=plan["plateau_patience"],
        threshold=plan["minimum_development_improvement"], threshold_mode="abs",
        min_lr=[plan["encoder_lr"] / 32, plan["head_lr"] / 32])
    weights = torch.tensor(initializer["class_weights"], dtype=torch.float32, device=device)
    args.output.mkdir(parents=True)
    source_dir = args.output / "source"
    source_dir.mkdir()
    for name in ("finetune_pretrained.py", "train_pretrained.py", "pretrained_features.py", "model.py", "native_render.py"):
        (source_dir / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    history = []
    sampled_digest = hashlib.sha256()
    sampled_counts = np.zeros(5, dtype=np.int64)
    best_significant, stale_epochs, step = float("inf"), 0, 0
    started = time.perf_counter()
    for epoch in range(1, plan["max_epochs"] + 1):
        train_contextual_layers(encoder)
        head.train()
        losses = []
        for _ in range(plan["steps_per_epoch"]):
            xs, ys = [], []
            for choice in rng.integers(len(eligible), size=plan["batch_size"]):
                index, start, end, left, right = eligible[int(choice)]
                xs.append(input_window(audio["train"][index], left, right))
                target = rows["train"][index]["targets"][start:end]
                ys.append(target)
                sampled_counts += np.bincount(target[target >= 0], minlength=5)
                sampled_digest.update(f"{index}:{start}\n".encode())
            x = torch.from_numpy(np.stack(xs)).to(device)
            y = torch.from_numpy(np.stack(ys)).to(device)
            if step < plan["warmup_steps"]:
                for group, base in zip(optimizer.param_groups, [plan["encoder_lr"], plan["head_lr"]]):
                    group["lr"] = base * (step + 1) / plan["warmup_steps"]
            optimizer.zero_grad(set_to_none=True)
            features = encoder(x).last_hidden_state[:, CONTEXT:CONTEXT + 200]
            logits = head(features).transpose(1, 2)
            loss = torch.nn.functional.cross_entropy(logits, y, weight=weights, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters + list(head.parameters()), plan["gradient_clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            step += 1
            if step % 25 == 0:
                print(json.dumps({"epoch": epoch, "step": step, "train_loss": float(np.mean(losses)),
                                  "elapsed_seconds": time.perf_counter() - started}), flush=True)
        dev = extract_features(encoder, rows["development"][0], audio["development"][0], device)
        dev_loss = development_loss(cpu_head(head), [dev], weights.cpu())
        del dev
        checkpoint = args.output / f"epoch-{epoch}.pt"
        torch.save({"encoder": cpu_state(encoder), "head": cpu_state(head)}, checkpoint)
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "development_loss": dev_loss,
                  "learning_rates": [group["lr"] for group in optimizer.param_groups],
                  "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
                  "elapsed_seconds": time.perf_counter() - started}
        history.append(record)
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        scheduler.step(dev_loss)
        if dev_loss < best_significant - plan["minimum_development_improvement"]:
            best_significant, stale_epochs = dev_loss, 0
        else:
            stale_epochs += 1
        if stale_epochs >= plan["early_stop_patience"]:
            break
    core = load_core(args.core)
    candidates = []
    for candidate in sorted(history, key=lambda r: r["development_loss"])[:3]:
        checkpoint = torch.load(candidate["checkpoint"], weights_only=True)
        encoder.load_state_dict(checkpoint["encoder"])
        head.load_state_dict(checkpoint["head"])
        dev = extract_features(encoder, rows["development"][0], audio["development"][0], device)
        report = offline_report(cpu_head(head), dev, plan["thresholds"], core,
                                args.output / f"development-epoch-{candidate['epoch']}.npz")
        candidates.append({**candidate, "report": report})
        del dev
    selected = choose_candidate(candidates)
    # A diagnostic checkpoint can exist even when no safe operating point does.
    diagnostic_epoch = selected["epoch"] if selected else min(history, key=lambda r: r["development_loss"])["epoch"]
    checkpoint = torch.load(args.output / f"epoch-{diagnostic_epoch}.pt", weights_only=True)
    encoder.load_state_dict(checkpoint["encoder"])
    head.load_state_dict(checkpoint["head"])
    pilot = extract_features(encoder, rows["pilot"][0], audio["pilot"][0], device)
    pilot_report = offline_report(cpu_head(head), pilot, plan["thresholds"], core, args.output / "pilot.npz")
    tracked = [args.plan, args.head / "report.json", initial_path, args.data / "dataset.json",
               args.features / "features.json", args.model / "resource.json", args.core, *sorted(source_dir.iterdir())]
    tracked.append(Path(inspect.getfile(type(encoder))))
    report = {"status": "offline_partial_encoder_finetuning_only", "plan": plan,
              "initial_head_epoch": initial_epoch, "history": history,
              "stop_reason": "development_plateau" if stale_epochs >= plan["early_stop_patience"] else "max_epochs",
              "encoder_parameters": sum(p.numel() for p in encoder.parameters()),
              "trainable_encoder_parameters": sum(p.numel() for p in encoder.parameters() if p.requires_grad),
              "head_parameters": sum(p.numel() for p in head.parameters()), "eligible_training_windows": len(eligible),
              "sampled_target_counts_20ms": sampled_counts.tolist(), "sampling_sha256": sampled_digest.hexdigest(),
              "development_candidates": candidates, "selected_operating_point": selected,
              "diagnostic_epoch": diagnostic_epoch, "pilot": pilot_report,
              "source_sha256": {str(path): digest(path) for path in tracked},
              "data_license": manifest["license"], "data_attribution": manifest["attribution"], "resource": resource,
              "encoder_training_config": {key: getattr(encoder.config, key) for key in
                  ("apply_spec_augment", "hidden_dropout", "attention_dropout", "feat_proj_dropout", "layerdrop")},
              "versions": {name: version(name) for name in ("torch", "transformers", "numpy", "safetensors")},
              "human_labels_verified": False, "chinese_quality_verified": False, "streaming_verified": False,
              "model_enabled": False, "mvp_acceptance_verified": False}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(args.output / "report.json"), "selected": selected}), flush=True)


if __name__ == "__main__":
    main()
