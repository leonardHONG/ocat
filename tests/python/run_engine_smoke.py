from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import tempfile
from pathlib import Path

from ocat.converter import build_artifact


def _tensor_shapes() -> dict[str, tuple[int, ...]]:
    return {
        "model.embed_tokens.weight": (7, 4),
        "model.layers.0.input_layernorm.weight": (4,),
        "model.layers.0.self_attn.q_proj.weight": (4, 4),
        "model.layers.0.self_attn.k_proj.weight": (2, 4),
        "model.layers.0.self_attn.v_proj.weight": (2, 4),
        "model.layers.0.self_attn.q_norm.weight": (2,),
        "model.layers.0.self_attn.k_norm.weight": (2,),
        "model.layers.0.self_attn.o_proj.weight": (4, 4),
        "model.layers.0.post_attention_layernorm.weight": (4,),
        "model.layers.0.mlp.gate_proj.weight": (5, 4),
        "model.layers.0.mlp.up_proj.weight": (5, 4),
        "model.layers.0.mlp.down_proj.weight": (4, 5),
        "model.norm.weight": (4,),
    }


def _elements(shape: tuple[int, ...]) -> int:
    result = 1
    for dimension in shape:
        result *= dimension
    return result


def _bf16(value: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    bits += 0x7FFF + ((bits >> 16) & 1)
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFF0000))[0]


def _bf16_bytes(values: list[float]) -> bytes:
    output = bytearray()
    for value in values:
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        bits += 0x7FFF + ((bits >> 16) & 1)
        output.extend(struct.pack("<H", (bits >> 16) & 0xFFFF))
    return bytes(output)


def _weight_values(name: str, shape: tuple[int, ...], seed: int) -> list[float]:
    count = _elements(shape)
    if name.endswith("norm.weight"):
        return [1.0] * count
    return [_bf16((((seed * 7 + index * 3) % 17) - 8) / 64.0) for index in range(count)]


def _write_source(root: Path) -> dict[str, list[float]]:
    config = {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "dtype": "bfloat16",
        "head_dim": 2,
        "hidden_act": "silu",
        "hidden_size": 4,
        "intermediate_size": 5,
        "max_position_embeddings": 8,
        "model_type": "qwen3",
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "num_key_value_heads": 1,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "sliding_window": None,
        "tie_word_embeddings": True,
        "vocab_size": 7,
    }
    (root / "config.json").write_text(
        json.dumps(config, sort_keys=True), encoding="utf-8"
    )
    (root / "generation_config.json").write_text(
        json.dumps({"do_sample": False, "eos_token_id": 6}),
        encoding="utf-8",
    )
    (root / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")

    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    payloads: list[bytes] = []
    weights: dict[str, list[float]] = {}
    cursor = 0
    for seed, (name, shape) in enumerate(_tensor_shapes().items(), start=1):
        values = _weight_values(name, shape, seed)
        weights[name] = values
        payload = _bf16_bytes(values)
        payloads.append(payload)
        header[name] = {
            "data_offsets": [cursor, cursor + len(payload)],
            "dtype": "BF16",
            "shape": list(shape),
        }
        cursor += len(payload)
    encoded = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    with (root / "model.safetensors").open("wb") as output:
        output.write(struct.pack("<Q", len(encoded)))
        output.write(encoded)
        for payload in payloads:
            output.write(payload)
    return weights


def _matrix(flat: list[float], rows: int, columns: int) -> list[list[float]]:
    return [flat[row * columns : (row + 1) * columns] for row in range(rows)]


def _gemm(
    inputs: list[list[float]], weights: list[list[float]], *, round_output: bool
) -> list[list[float]]:
    result: list[list[float]] = []
    for row in inputs:
        output_row = []
        for weight in weights:
            value = sum(left * right for left, right in zip(row, weight, strict=True))
            output_row.append(_bf16(value) if round_output else value)
        result.append(output_row)
    return result


def _rmsnorm(
    rows: list[list[float]], weight: list[float], eps: float = 1e-6
) -> list[list[float]]:
    output = []
    for row in rows:
        inverse = 1.0 / math.sqrt(sum(value * value for value in row) / len(row) + eps)
        output.append(
            [
                _bf16(value * inverse * scale)
                for value, scale in zip(row, weight, strict=True)
            ]
        )
    return output


def _forward(tokens: list[int], weights: dict[str, list[float]]) -> list[float]:
    hidden_size = 4
    q_heads = 2
    kv_heads = 1
    head_dim = 2
    intermediate = 5
    embedding = _matrix(weights["model.embed_tokens.weight"], 7, hidden_size)
    hidden = [embedding[token][:] for token in tokens]
    norm = _rmsnorm(hidden, weights["model.layers.0.input_layernorm.weight"])
    q_weight = _matrix(
        weights["model.layers.0.self_attn.q_proj.weight"], 4, hidden_size
    )
    k_weight = _matrix(
        weights["model.layers.0.self_attn.k_proj.weight"], 2, hidden_size
    )
    v_weight = _matrix(
        weights["model.layers.0.self_attn.v_proj.weight"], 2, hidden_size
    )
    q = _gemm(norm, q_weight, round_output=True)
    k = _gemm(norm, k_weight, round_output=True)
    value = _gemm(norm, v_weight, round_output=True)
    q_norm_weight = weights["model.layers.0.self_attn.q_norm.weight"]
    k_norm_weight = weights["model.layers.0.self_attn.k_norm.weight"]
    for token_index in range(len(tokens)):
        for head in range(q_heads):
            start = head * head_dim
            q[token_index][start : start + head_dim] = _rmsnorm(
                [q[token_index][start : start + head_dim]], q_norm_weight
            )[0]
        k[token_index] = _rmsnorm([k[token_index]], k_norm_weight)[0]

    for position in range(len(tokens)):
        sine = math.sin(float(position))
        cosine = math.cos(float(position))
        for tensor, heads in ((q, q_heads), (k, kv_heads)):
            for head in range(heads):
                start = head * head_dim
                first = tensor[position][start]
                second = tensor[position][start + 1]
                tensor[position][start] = _bf16(first * cosine - second * sine)
                tensor[position][start + 1] = _bf16(second * cosine + first * sine)

    attention: list[list[float]] = []
    scale = 1.0 / math.sqrt(head_dim)
    for query_position in range(len(tokens)):
        row: list[float] = []
        for query_head in range(q_heads):
            q_start = query_head * head_dim
            scores = []
            for key_position in range(query_position + 1):
                score = sum(
                    q[query_position][q_start + column] * k[key_position][column]
                    for column in range(head_dim)
                )
                scores.append(score * scale)
            maximum = max(scores)
            probabilities = [math.exp(score - maximum) for score in scores]
            denominator = sum(probabilities)
            for column in range(head_dim):
                output = (
                    sum(
                        probability * value[key_position][column]
                        for key_position, probability in enumerate(probabilities)
                    )
                    / denominator
                )
                row.append(_bf16(output))
        attention.append(row)

    o_weight = _matrix(
        weights["model.layers.0.self_attn.o_proj.weight"], hidden_size, 4
    )
    projected = _gemm(attention, o_weight, round_output=True)
    hidden = [
        [_bf16(left + right) for left, right in zip(base, update, strict=True)]
        for base, update in zip(hidden, projected, strict=True)
    ]
    post_norm = _rmsnorm(
        hidden, weights["model.layers.0.post_attention_layernorm.weight"]
    )
    gate_weight = _matrix(
        weights["model.layers.0.mlp.gate_proj.weight"],
        intermediate,
        hidden_size,
    )
    up_weight = _matrix(
        weights["model.layers.0.mlp.up_proj.weight"],
        intermediate,
        hidden_size,
    )
    gate = _gemm(post_norm, gate_weight, round_output=True)
    up = _gemm(post_norm, up_weight, round_output=True)
    activated = [
        [
            _bf16((gate_value / (1.0 + math.exp(-gate_value))) * up_value)
            for gate_value, up_value in zip(gate_row, up_row, strict=True)
        ]
        for gate_row, up_row in zip(gate, up, strict=True)
    ]
    down_weight = _matrix(
        weights["model.layers.0.mlp.down_proj.weight"],
        hidden_size,
        intermediate,
    )
    down = _gemm(activated, down_weight, round_output=True)
    hidden = [
        [_bf16(left + right) for left, right in zip(base, update, strict=True)]
        for base, update in zip(hidden, down, strict=True)
    ]
    final = _rmsnorm(hidden, weights["model.norm.weight"])
    return _gemm([final[-1]], embedding, round_output=False)[0]


def _argmax(values: list[float]) -> int:
    return max(range(len(values)), key=lambda index: (values[index], -index))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source"
        artifact = root / "artifact"
        source.mkdir()
        weights = _write_source(source)
        build_artifact(source, artifact, max_shard_size=256, chunk_size=31)
        completed = subprocess.run(
            [str(args.runner), str(artifact)],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode == 77:
            raise SystemExit(77)
        completed.check_returncode()
        lines = completed.stdout.splitlines()
        actual_logits = [float(value) for value in lines[0].split()[1:]]
        actual_forced = [float(value) for value in lines[1].split()[1:]]
        actual_tokens = [int(value) for value in lines[2].split()[1:]]
        expected_logits = _forward([1, 2], weights)
        for actual, expected in zip(actual_logits, expected_logits, strict=True):
            if not math.isclose(actual, expected, rel_tol=2e-2, abs_tol=2e-2):
                raise AssertionError(
                    f"logit mismatch: actual={actual}, expected={expected}"
                )
        expected_forced = _forward([1, 2, 3], weights)
        for actual, expected in zip(actual_forced, expected_forced, strict=True):
            if not math.isclose(actual, expected, rel_tol=2e-2, abs_tol=2e-2):
                raise AssertionError(
                    "teacher-forced logit mismatch: "
                    f"actual={actual}, expected={expected}"
                )
        first = _argmax(expected_logits)
        second = _argmax(_forward([1, 2, first], weights))
        if actual_tokens != [first, second]:
            raise AssertionError(
                f"token mismatch: actual={actual_tokens}, expected={[first, second]}"
            )


if __name__ == "__main__":
    main()
