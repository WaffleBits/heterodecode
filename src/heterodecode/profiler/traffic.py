"""Analytical decode traffic model with explicit assumptions."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from heterodecode.config import DecodeStrategy, ModelConfig
from heterodecode.memory.kv_cache import kv_bytes_per_cached_token


@dataclass(frozen=True)
class TrafficCase:
    context_tokens: int
    batch_size: int
    strategy: str
    weight_read_bytes_per_output_token: int
    kv_read_bytes_per_output_token: int
    kv_write_bytes_per_output_token: int
    selector_summary_bytes_per_output_token: int
    total_bytes_per_output_token: int
    kv_capacity_bytes: int
    selected_blocks: int
    total_blocks: int
    reduction_vs_dense_fp16: float


def _logical_bytes(
    model: ModelConfig,
    strategy: DecodeStrategy,
    context_tokens: int,
    batch_size: int,
) -> tuple[int, int, int, int, int, int, int]:
    strategy.validate()
    if context_tokens <= 0 or batch_size <= 0:
        raise ValueError("context_tokens and batch_size must be positive")

    weight_bytes = math.ceil(model.parameter_count * strategy.weight_bits / 8)
    weight_per_output = math.ceil(weight_bytes / batch_size)
    kv_token_bytes = kv_bytes_per_cached_token(model, strategy.kv_bits)
    total_blocks = math.ceil(context_tokens / strategy.block_size)
    selected_blocks = max(
        1,
        min(total_blocks, math.ceil(total_blocks * strategy.selected_block_fraction)),
    )
    selected_tokens = min(context_tokens, selected_blocks * strategy.block_size)
    kv_read = kv_token_bytes * selected_tokens
    kv_write = kv_token_bytes

    summary_scalars = (
        model.num_hidden_layers
        * model.num_key_value_heads
        * total_blocks
        * strategy.summary_dimensions
    )
    summary_bytes = math.ceil(summary_scalars * strategy.summary_bits / 8)
    if selected_blocks == total_blocks:
        summary_bytes = 0

    total = weight_per_output + kv_read + kv_write + summary_bytes
    capacity = kv_token_bytes * context_tokens * batch_size
    return (
        weight_per_output,
        kv_read,
        kv_write,
        summary_bytes,
        total,
        capacity,
        selected_blocks,
    )


def profile_case(
    model: ModelConfig,
    strategy: DecodeStrategy,
    context_tokens: int,
    batch_size: int,
) -> TrafficCase:
    values = _logical_bytes(model, strategy, context_tokens, batch_size)
    dense = DecodeStrategy(name="dense-fp16")
    dense_total = _logical_bytes(model, dense, context_tokens, batch_size)[4]
    total_blocks = math.ceil(context_tokens / strategy.block_size)
    return TrafficCase(
        context_tokens=context_tokens,
        batch_size=batch_size,
        strategy=strategy.name,
        weight_read_bytes_per_output_token=values[0],
        kv_read_bytes_per_output_token=values[1],
        kv_write_bytes_per_output_token=values[2],
        selector_summary_bytes_per_output_token=values[3],
        total_bytes_per_output_token=values[4],
        kv_capacity_bytes=values[5],
        selected_blocks=values[6],
        total_blocks=total_blocks,
        reduction_vs_dense_fp16=dense_total / values[4],
    )


def build_sweep(
    model: ModelConfig,
    contexts: list[int],
    batches: list[int],
) -> dict[str, object]:
    strategies = [
        DecodeStrategy(name="dense-fp16"),
        DecodeStrategy(name="dense-int8-kv", kv_bits=8),
        DecodeStrategy(name="dense-int4-kv", kv_bits=4),
        DecodeStrategy(
            name="int8-kv-select-25pct",
            kv_bits=8,
            selected_block_fraction=0.25,
        ),
        DecodeStrategy(
            name="int4-kv-select-25pct",
            weight_bits=8,
            kv_bits=4,
            selected_block_fraction=0.25,
        ),
    ]
    cases = [
        asdict(profile_case(model, strategy, context, batch))
        for context in contexts
        for batch in batches
        for strategy in strategies
    ]
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model.to_dict(),
        "contexts": contexts,
        "batch_sizes": batches,
        "cases": cases,
        "claim_boundary": (
            "Logical traffic projection. It is not a measurement of GPU DRAM "
            "transactions, cache behavior, board power, or silicon energy."
        ),
        "assumptions": [
            "Weights are logically read once per batch and amortized over output tokens.",
            "Dense attention reads every cached K and V scalar once per layer.",
            "Selective attention reads complete selected blocks plus compact summaries.",
            (
                "Allocator metadata, page tables, temporary tensors, and cache-line "
                "overfetch are excluded."
            ),
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/qwen2_5_1_5b_instruct.json"),
    )
    parser.add_argument("--contexts", default="512,2048,8192,32768")
    parser.add_argument("--batches", default="1,4,16")
    parser.add_argument("--output", type=Path, default=Path("artifacts/decode_traffic.json"))
    args = parser.parse_args(argv)

    contexts = [int(value) for value in args.contexts.split(",")]
    batches = [int(value) for value in args.batches.split(",")]
    report = build_sweep(ModelConfig.from_json(args.model), contexts, batches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(report['cases'])} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
