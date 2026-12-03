"""Prepare the local MLX-Serve fast variant from the official unmodified 4-bit model."""
import argparse
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
import mlx.core as mx

MODEL_SHA256 = "ca6168b04de886fe174293a7d00181f6931d54683daace054a024837663943d1"


def prepare(source, dest):
    if dest.exists():
        raise FileExistsError(dest)
    weight_file = source / "model.safetensors"
    with weight_file.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != MODEL_SHA256:
            raise ValueError("Expected the OpenBMB 4-bit checkpoint identified in the benchmark")
        stream.seek(0)
        header = json.loads(stream.read(struct.unpack("<Q", stream.read(8))[0]))
    config = json.loads((source / "config.json").read_text())
    if config["model_type"] != "minicpm5_moe":
        raise ValueError("Expected minicpm5_moe")
    config["model_type"] = "minicpm5_greedy"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir()
        for name in ("model.safetensors", "generation_config.json", "chat_template.jinja", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"):
            (stage / name).hardlink_to(source / name)
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        head = mx.load(str(weight_file))["lm_head.weight"]
        parts = {"weights": [], "scales": [], "biases": [], "margin": []}
        for start in range(0, head.shape[0], 2048):
            original = head[start:start + 2048].astype(mx.float32)
            codes, scales, biases = mx.quantize(original, group_size=64, bits=4)
            reconstructed = mx.dequantize(codes, scales, biases, group_size=64, bits=4)
            residual = mx.linalg.norm(original - reconstructed, axis=1)
            envelope = mx.sqrt(mx.sum((mx.abs(biases) + 15 * mx.abs(scales)) ** 2, axis=1) * 64)
            margin = 1.001 * residual + 0.001 * (mx.linalg.norm(original, axis=1) + 2 * envelope)
            if not mx.all(mx.isfinite(margin)).item():
                raise ValueError("Invalid scout margin")
            for values, tensor in zip(parts.values(), (codes, scales, biases, margin)):
                values.append(tensor)
        tensors = {"scout." + k: mx.concatenate(v) for k, v in parts.items()}
        mx.save_safetensors(str(stage / "scout.safetensors"), tensors)
        names = {k: weight_file.name for k in header if k != "__metadata__"}
        names.update({k: "scout.safetensors" for k in tensors})
        size = sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in header.items() if k != "__metadata__")
        index = {"metadata": {"total_size": size + sum(v.nbytes for v in tensors.values())}, "weight_map": names}
        (stage / "model.safetensors.index.json").write_text(json.dumps(index) + "\n")
        os.rename(stage, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.dest.resolve())
