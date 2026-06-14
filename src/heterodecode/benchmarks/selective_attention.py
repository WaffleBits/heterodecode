"""Deterministic software evaluation of block-selective attention."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path

from heterodecode.memory.kv_cache import (
    block_summaries,
    dequantize_symmetric,
    dot,
    quantize_symmetric,
    select_topk_blocks,
)


def _softmax(values: list[float]) -> list[float]:
    maximum = max(values)
    exponentials = [math.exp(value - maximum) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _weighted_sum(weights: list[float], values: list[list[float]]) -> list[float]:
    return [
        sum(weight * row[index] for weight, row in zip(weights, values, strict=True))
        for index in range(len(values[0]))
    ]


def _cosine(left: list[float], right: list[float]) -> float:
    denominator = math.sqrt(dot(left, left) * dot(right, right))
    return dot(left, right) / denominator if denominator else 1.0


def _normalized_rmse(actual: list[float], expected: list[float]) -> float:
    mse = sum((a - b) ** 2 for a, b in zip(actual, expected, strict=True)) / len(actual)
    reference = math.sqrt(sum(value**2 for value in expected) / len(expected))
    return math.sqrt(mse) / max(reference, 1e-12)


def evaluate_trial(
    seed: int,
    context_tokens: int,
    head_dim: int,
    value_dim: int,
    block_size: int,
    top_k: int,
    kv_bits: int,
    workload: str = "block-correlated",
) -> dict[str, float | int]:
    randomizer = random.Random(seed)
    if workload == "block-correlated":
        total_blocks = math.ceil(context_tokens / block_size)
        centers = [
            [randomizer.gauss(0, 1) for _ in range(head_dim)]
            for _ in range(total_blocks)
        ]
        target_block = randomizer.randrange(total_blocks)
        query = [
            value + randomizer.gauss(0, 0.1) for value in centers[target_block]
        ]
        keys = []
        values = []
        for token_id in range(context_tokens):
            center = centers[token_id // block_size]
            key = [value + randomizer.gauss(0, 0.25) for value in center]
            keys.append(key)
            values.append(
                [
                    center[index % head_dim] + randomizer.gauss(0, 0.1)
                    for index in range(value_dim)
                ]
            )
    elif workload == "independent-random":
        query = [randomizer.gauss(0, 1) for _ in range(head_dim)]
        keys = [
            [randomizer.gauss(0, 1) for _ in range(head_dim)]
            for _ in range(context_tokens)
        ]
        values = [
            [randomizer.gauss(0, 1) for _ in range(value_dim)]
            for _ in range(context_tokens)
        ]
    else:
        raise ValueError(f"unsupported workload: {workload}")

    if kv_bits < 16:
        quantized_keys = []
        for row in keys:
            packed, scale = quantize_symmetric(row, kv_bits)
            quantized_keys.append(dequantize_symmetric(packed, scale))
        quantized_values = []
        for row in values:
            packed, scale = quantize_symmetric(row, kv_bits)
            quantized_values.append(dequantize_symmetric(packed, scale))
    else:
        quantized_keys = keys
        quantized_values = values

    scale = 1 / math.sqrt(head_dim)
    dense_logits = [dot(query, row) * scale for row in keys]
    dense_weights = _softmax(dense_logits)
    dense_output = _weighted_sum(dense_weights, values)

    summaries = block_summaries(quantized_keys, block_size)
    selected = select_topk_blocks(query, summaries, top_k)
    selected_block_ids = {block_id for block_id, _ in selected}
    selected_token_ids = [
        token_id
        for token_id in range(context_tokens)
        if token_id // block_size in selected_block_ids
    ]
    sparse_logits = [
        dot(query, quantized_keys[token_id]) * scale for token_id in selected_token_ids
    ]
    sparse_weights = _softmax(sparse_logits)
    sparse_output = _weighted_sum(
        sparse_weights,
        [quantized_values[token_id] for token_id in selected_token_ids],
    )

    dense_top_ids = set(
        sorted(range(context_tokens), key=lambda index: dense_weights[index], reverse=True)[
            : len(selected_token_ids)
        ]
    )
    attention_mass = sum(dense_weights[index] for index in selected_token_ids)
    token_recall = len(dense_top_ids.intersection(selected_token_ids)) / len(dense_top_ids)
    return {
        "attention_mass_recall": attention_mass,
        "top_token_recall": token_recall,
        "output_cosine_similarity": _cosine(sparse_output, dense_output),
        "output_normalized_rmse": _normalized_rmse(sparse_output, dense_output),
        "selected_tokens": len(selected_token_ids),
        "traffic_reduction": context_tokens / len(selected_token_ids),
    }


def build_report(
    trials: int,
    context_tokens: int,
    head_dim: int,
    block_size: int,
    selected_fractions: list[float],
    kv_bits_values: list[int],
    workloads: list[str] | None = None,
) -> dict[str, object]:
    cases = []
    total_blocks = math.ceil(context_tokens / block_size)
    selected_workloads = workloads or ["block-correlated", "independent-random"]
    for workload in selected_workloads:
        for kv_bits in kv_bits_values:
            for fraction in selected_fractions:
                top_k = max(1, min(total_blocks, math.ceil(total_blocks * fraction)))
                results = [
                    evaluate_trial(
                        seed=17 + index,
                        context_tokens=context_tokens,
                        head_dim=head_dim,
                        value_dim=head_dim,
                        block_size=block_size,
                        top_k=top_k,
                        kv_bits=kv_bits,
                        workload=workload,
                    )
                    for index in range(trials)
                ]
                cases.append(
                    {
                        "workload": workload,
                        "kv_bits": kv_bits,
                        "selected_block_fraction": fraction,
                        "top_k_blocks": top_k,
                        "trials": trials,
                        **{
                            key: statistics.fmean(float(result[key]) for result in results)
                            for key in (
                                "attention_mass_recall",
                                "top_token_recall",
                                "output_cosine_similarity",
                                "output_normalized_rmse",
                                "traffic_reduction",
                            )
                        },
                    }
                )

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "workload": {
            "context_tokens": context_tokens,
            "head_dim": head_dim,
            "block_size": block_size,
        },
        "cases": cases,
        "claim_boundary": (
            "Synthetic attention-head experiments include a block-correlated workload and "
            "an independent-random stress case. They validate algorithm behavior, not "
            "language-model perplexity or task accuracy."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--fractions", default="0.125,0.25,0.5,1.0")
    parser.add_argument("--kv-bits", default="4,8,16")
    parser.add_argument(
        "--workloads",
        default="block-correlated,independent-random",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/selective_attention_quality.json"),
    )
    args = parser.parse_args(argv)

    report = build_report(
        trials=args.trials,
        context_tokens=args.context,
        head_dim=args.head_dim,
        block_size=args.block_size,
        selected_fractions=[float(value) for value in args.fractions.split(",")],
        kv_bits_values=[int(value) for value in args.kv_bits.split(",")],
        workloads=args.workloads.split(","),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(report['cases'])} quality cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
