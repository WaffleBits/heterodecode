"""KV-cache capacity, traffic, quantization, and block-selection helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence

from heterodecode.config import ModelConfig


def kv_bytes_per_cached_token(model: ModelConfig, bits: int) -> int:
    """Return K plus V storage for one sequence token across every layer."""
    if bits not in {4, 8, 16}:
        raise ValueError("bits must be 4, 8, or 16")
    scalar_count = (
        2 * model.num_hidden_layers * model.num_key_value_heads * model.head_dim
    )
    return math.ceil(scalar_count * bits / 8)


def kv_capacity_bytes(model: ModelConfig, context_tokens: int, batch_size: int, bits: int) -> int:
    if context_tokens <= 0 or batch_size <= 0:
        raise ValueError("context_tokens and batch_size must be positive")
    return kv_bytes_per_cached_token(model, bits) * context_tokens * batch_size


def quantize_symmetric(values: Sequence[float], bits: int) -> tuple[list[int], float]:
    """Quantize one vector with a symmetric signed scale."""
    if bits not in {4, 8}:
        raise ValueError("bits must be 4 or 8")
    if not values:
        raise ValueError("values must not be empty")
    bound = (1 << (bits - 1)) - 1
    peak = max(abs(float(value)) for value in values)
    scale = peak / bound if peak else 1.0
    quantized = [
        max(-bound, min(bound, round(float(value) / scale))) for value in values
    ]
    return quantized, scale


def dequantize_symmetric(values: Sequence[int], scale: float) -> list[float]:
    if scale <= 0:
        raise ValueError("scale must be positive")
    return [int(value) * scale for value in values]


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have equal length")
    return sum(float(a) * float(b) for a, b in zip(left, right, strict=True))


def block_summaries(keys: Sequence[Sequence[float]], block_size: int) -> list[list[float]]:
    if not keys or not keys[0]:
        raise ValueError("keys must be a non-empty matrix")
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    dimensions = len(keys[0])
    summaries: list[list[float]] = []
    for start in range(0, len(keys), block_size):
        block = keys[start : start + block_size]
        if any(len(row) != dimensions for row in block):
            raise ValueError("all key vectors must have equal length")
        summaries.append(
            [sum(float(row[index]) for row in block) / len(block) for index in range(dimensions)]
        )
    return summaries


def select_topk_blocks(
    query: Sequence[float],
    summaries: Sequence[Sequence[float]],
    top_k: int,
) -> list[tuple[int, float]]:
    if not 0 < top_k <= len(summaries):
        raise ValueError("top_k must be within the available block count")
    ranked = [(index, dot(query, summary)) for index, summary in enumerate(summaries)]
    return sorted(ranked, key=lambda item: (-item[1], item[0]))[:top_k]

