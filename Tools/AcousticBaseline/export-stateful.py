#!/usr/bin/env python3
"""Export the existing width-256 causal TCN with explicit bounded layer history."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F

from model import CONTEXT, DILATIONS, FillerTCN


class StatefulTCN(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, history):
        x = F.relu(self.model.input((features - self.model.mean) / self.model.std))
        next_history = []
        offset = 0
        for block, dilation in zip(self.model.blocks, DILATIONS):
            left = 2 * dilation
            window = torch.cat((history[:, :, offset:offset + left], x), dim=2)
            next_history.append(window[:, :, 1:])
            x = F.relu(x + block.conv(window))
            offset += left
        return torch.softmax(self.model.output(x)[:, :, 0], dim=1), torch.cat(next_history, dim=2)


def single_frame_gemm(graph):
    """Rewrite this TCN's seven single-position convolutions without changing weights."""
    inferred = onnx.shape_inference.infer_shapes(graph, strict_mode=True)
    shapes = {value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
              for value in [*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output]}
    initializers = {value.name: value for value in graph.graph.initializer}
    nodes, converted = [], 0
    for node in graph.graph.node:
        if node.op_type != "Conv":
            nodes.append(node)
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        weight = onnx.numpy_helper.to_array(initializers[node.input[1]])
        bias = onnx.numpy_helper.to_array(initializers[node.input[2]])
        outputs, channels, kernel = weight.shape
        dilation = attrs["dilations"][0]
        if (attrs.get("group", 1) != 1 or attrs["pads"] != [0, 0] or attrs["strides"] != [1]
                or kernel not in (1, 3) or weight.dtype != np.float32 or bias.shape != (outputs,)
                or shapes[node.input[0]] != [1, channels, (kernel - 1) * dilation + 1]
                or shapes[node.output[0]] != [1, outputs, 1]):
            raise ValueError("Gemm export requires the fixed single-frame TCN convolution schema")
        prefix = "single_frame_" + str(converted)

        def constant(suffix, array):
            name = prefix + "_" + suffix
            if name in initializers:
                raise ValueError("Gemm export initializer name already exists")
            graph.graph.initializer.append(onnx.numpy_helper.from_array(np.asarray(array), name))
            return name

        matrix = constant("matrix", weight.reshape(outputs, channels * kernel))
        axes = constant("axes", np.array([2], dtype=np.int64))
        selected = node.input[0]
        if kernel == 3:
            indexes = constant("indexes", np.array([0, dilation, 2 * dilation], dtype=np.int64))
            selected = prefix + "_selected"
            nodes.append(onnx.helper.make_node("Gather", [node.input[0], indexes], [selected], axis=2))
        flat, multiplied = prefix + "_flat", prefix + "_product"
        nodes.extend([
            onnx.helper.make_node("Flatten", [selected], [flat], axis=1),
            onnx.helper.make_node("Gemm", [flat, matrix, node.input[2]], [multiplied], transB=1),
            onnx.helper.make_node("Unsqueeze", [multiplied, axes], list(node.output)),
        ])
        converted += 1
    if converted != 7:
        raise ValueError("Gemm export requires exactly seven TCN convolutions")
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input}
    retained = [value for value in graph.graph.initializer if value.name in used]
    del graph.graph.initializer[:]
    graph.graph.initializer.extend(retained)
    onnx.checker.check_model(graph, full_check=True)
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--single-frame-gemm", action="store_true",
                        help="Export the validated single-frame matrix graph; retains the same weights and history schema")
    args = parser.parse_args()
    metadata = json.loads((args.source / "model.json").read_text())
    if metadata["width"] != 256 or metadata["context_frames"] != CONTEXT:
        raise ValueError("This runtime schema requires the existing width-256, 63-frame TCN")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if digest(args.source / "filler.onnx") != metadata["onnx_sha256"]:
        raise ValueError("Reference ONNX digest differs from its metadata")
    torch.set_num_threads(1)
    model = FillerTCN(np.zeros(40), np.ones(40), width=256).eval()
    model.load_state_dict(torch.load(args.source / "weights.pt", map_location="cpu", weights_only=True))
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "filler.onnx"
    torch.onnx.export(StatefulTCN(model).eval(), (torch.zeros(1, 40, 1), torch.zeros(1, 256, 62)), output,
                      input_names=["features", "history"], output_names=["probabilities", "next_history"],
                      opset_version=18, dynamo=False, external_data=False)
    if args.single_frame_gemm:
        onnx.save(single_frame_gemm(onnx.load(output)), output)
    onnx.checker.check_model(str(output))
    metadata["stateful_runtime"] = {
        "schema_version": 1, "history_shape": [1, 256, 62], "history_bytes": 63488,
        "decision_warmup_frames": 63, "reference_onnx_sha256": metadata["onnx_sha256"],
        "single_frame_gemm": args.single_frame_gemm,
        "source_weights_sha256": digest(args.source / "weights.pt"),
        "source_metadata_sha256": digest(args.source / "model.json"),
        "exporter_sha256": digest(Path(__file__)), "model_source_sha256": digest(Path(__file__).with_name("model.py")),
        "qualification": "Requires probability, decision, reset and native runtime parity; no quality upgrade",
    }
    # The original export's numerical check is not evidence for this new graph.
    metadata["stateful_runtime"]["reference_onnx_parity_max_abs_error"] = metadata.pop("onnx_parity_max_abs_error", None)
    metadata["onnx_sha256"] = digest(output)
    metadata["onnx_bytes"] = output.stat().st_size
    (args.output / "model.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"status": "exported_pending_runtime_verification", "onnx_sha256": metadata["onnx_sha256"]}))


if __name__ == "__main__":
    main()
