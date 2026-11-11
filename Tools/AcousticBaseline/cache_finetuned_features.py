#!/usr/bin/env python3
"""Cache a verified finetuned encoder for controlled, offline classifier experiments."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from finetune_pretrained import extract_features
from pretrained_features import digest, load_encoder, read_audio
from train_pretrained import load_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, default=Path("build/models/distilhubert-finetuned-v1"))
    parser.add_argument("--base", type=Path, default=Path(".cache/pretrained/distilhubert"))
    parser.add_argument("--data", type=Path, default=Path(".cache/acoustic-expanded-v3"))
    parser.add_argument("--features", type=Path, default=Path(".cache/distilhubert-frozen-v1"))
    parser.add_argument("--audio", type=Path, default=Path(".cache/baseline"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; preserve the previous cache")
    parent = json.loads((args.parent / "report.json").read_text())
    epoch = min(parent["history"], key=lambda row: row["development_loss"])
    checkpoint = Path(epoch["checkpoint"])
    if digest(checkpoint) != epoch["checkpoint_sha256"]:
        raise ValueError("Finetuned checkpoint changed")
    torch.set_num_threads(2)
    encoder, _, resource = load_encoder(args.base, "mps")
    encoder.load_state_dict(torch.load(checkpoint, weights_only=True)["encoder"])
    _, cache, rows = load_rows(args.data, args.features)
    if digest(args.data / "dataset.json") != parent["plan"]["dataset_sha256"]:
        raise ValueError("Finetuning and cache datasets differ")
    args.output.mkdir(parents=True)
    records = []
    for split, entries in rows.items():
        for row in entries:
            path = args.audio / f"{row['source']['session']}.Mix-Headset.wav"
            if digest(path) != row["source"]["sha256"]:
                raise ValueError("Source audio changed")
            started = time.perf_counter()
            features = extract_features(encoder, row, read_audio(path), "mps")["features"]
            feature_path = args.output / f"{row['source']['session']}.npy"
            context_path = args.output / f"{row['source']['session']}-context.npy"
            np.save(feature_path, features)
            np.save(context_path, row["context_end"])
            record = {"session": row["source"]["session"], "split": split, "frames": len(features),
                      "original_frames": len(row["labels"]), "features_file": feature_path.name,
                      "features_sha256": digest(feature_path), "context_file": context_path.name,
                      "context_sha256": digest(context_path), "work_seconds": time.perf_counter() - started}
            records.append(record)
            print(json.dumps(record), flush=True)
    result = {"status": "offline_finetuned_encoder_features_not_live", "resource": resource,
              "dataset_sha256": digest(args.data / "dataset.json"), "parameters": cache["parameters"],
              "encoder_checkpoint": str(checkpoint), "encoder_checkpoint_sha256": digest(checkpoint),
              "parent_report_sha256": digest(args.parent / "report.json"),
              "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                  ("cache_finetuned_features.py", "finetune_pretrained.py", "pretrained_features.py", "train_pretrained.py")},
              "sessions": records, "streaming_verified": False, "mvp_acceptance_verified": False}
    (args.output / "features.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
