"""Generate an explainable state and operator placement plan."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from heterodecode.config import DecodeStrategy, ModelConfig
from heterodecode.memory.kv_cache import kv_capacity_bytes


@dataclass(frozen=True)
class PlacementDecision:
    object_name: str
    object_kind: str
    location: str
    bytes: int
    rationale: str


def build_plan(
    model: ModelConfig,
    context_tokens: int,
    batch_size: int,
    local_sram_bytes: int,
    strategy: DecodeStrategy,
) -> dict[str, object]:
    if local_sram_bytes <= 0:
        raise ValueError("local_sram_bytes must be positive")
    strategy.validate()

    weight_bytes = math.ceil(model.parameter_count * strategy.weight_bits / 8)
    kv_bytes = kv_capacity_bytes(model, context_tokens, batch_size, strategy.kv_bits)
    working_set_bytes = batch_size * model.hidden_size * 8
    selector_bytes = (
        model.num_hidden_layers
        * model.num_key_value_heads
        * math.ceil(context_tokens / strategy.block_size)
        * strategy.summary_dimensions
        * strategy.summary_bits
        // 8
    )

    decisions = [
        PlacementDecision(
            object_name="model_weights",
            object_kind="state",
            location="external_memory",
            bytes=weight_bytes,
            rationale=(
                "The complete weight set exceeds local SRAM. Low-precision packed weights "
                "reduce external traffic and are staged per operator."
            ),
        ),
        PlacementDecision(
            object_name="active_weight_tile",
            object_kind="state",
            location="local_sram",
            bytes=min(local_sram_bytes // 2, 2 * 1024 * 1024),
            rationale="Double-buffered tiles overlap external-memory reads with vector execution.",
        ),
        PlacementDecision(
            object_name="kv_cache",
            object_kind="state",
            location="external_memory",
            bytes=kv_bytes,
            rationale=(
                "The full context does not fit in local SRAM. KV blocks remain paged in "
                "external memory and only selected blocks are gathered."
            ),
        ),
        PlacementDecision(
            object_name="kv_block_summaries",
            object_kind="state",
            location="local_sram" if selector_bytes <= local_sram_bytes // 4 else "external_memory",
            bytes=selector_bytes,
            rationale=(
                "Compact summaries are prioritized for local residency because reading them "
                "avoids fetching low-relevance KV blocks."
            ),
        ),
        PlacementDecision(
            object_name="decode_working_set",
            object_kind="state",
            location="local_sram",
            bytes=working_set_bytes,
            rationale=(
                "Residual, normalization, and partial-reduction vectors are reused immediately."
            ),
        ),
        PlacementDecision(
            object_name="rmsnorm_residual",
            object_kind="operator",
            location="fused_vector_engine",
            bytes=working_set_bytes,
            rationale="Fusion removes an intermediate external-memory round trip.",
        ),
        PlacementDecision(
            object_name="qk_block_scoring",
            object_kind="operator",
            location="kv_selector_engine",
            bytes=selector_bytes,
            rationale="A dedicated quantized dot-product path scores summaries before KV gather.",
        ),
        PlacementDecision(
            object_name="topk_block_selection",
            object_kind="operator",
            location="kv_selector_engine",
            bytes=0,
            rationale=(
                "Streaming insertion top-k avoids materializing and sorting all block scores."
            ),
        ),
        PlacementDecision(
            object_name="selected_attention",
            object_kind="operator",
            location="digital_matrix_vector_engine",
            bytes=kv_bytes,
            rationale="Only selected K/V blocks enter the exact attention accumulation path.",
        ),
        PlacementDecision(
            object_name="mlp_and_projections",
            object_kind="operator",
            location="digital_matrix_vector_engine",
            bytes=weight_bytes,
            rationale=(
                "Low-precision matrix-vector work stays digital until analog error is validated."
            ),
        ),
    ]

    return {
        "schema": "heterodecode.execution_plan.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model.to_dict(),
        "workload": {
            "context_tokens": context_tokens,
            "batch_size": batch_size,
        },
        "hardware": {"local_sram_bytes": local_sram_bytes},
        "strategy": strategy.to_dict(),
        "decisions": [asdict(decision) for decision in decisions],
        "objective": "minimize logical bytes moved per output token subject to local capacity",
        "claim_boundary": (
            "Placement output is analytical and does not represent measured hardware."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/qwen2_5_1_5b_instruct.json"),
    )
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--local-sram-mib", type=int, default=8)
    parser.add_argument("--kv-bits", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument("--selected-block-fraction", type=float, default=0.25)
    parser.add_argument("--output", type=Path, default=Path("artifacts/execution_plan.json"))
    args = parser.parse_args(argv)

    strategy = DecodeStrategy(
        name="compiler-selected",
        weight_bits=8,
        kv_bits=args.kv_bits,
        selected_block_fraction=args.selected_block_fraction,
    )
    plan = build_plan(
        ModelConfig.from_json(args.model),
        args.context,
        args.batch,
        args.local_sram_mib * 1024 * 1024,
        strategy,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(plan['decisions'])} placement decisions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
