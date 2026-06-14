from __future__ import annotations

from heterodecode.memory.kv_cache import (
    block_summaries,
    dequantize_symmetric,
    kv_bytes_per_cached_token,
    quantize_symmetric,
    select_topk_blocks,
)

from .test_config import model


def test_kv_bytes_per_token() -> None:
    assert kv_bytes_per_cached_token(model(), 16) == 1024
    assert kv_bytes_per_cached_token(model(), 4) == 256


def test_quantization_round_trip_is_bounded() -> None:
    values = [-1.0, -0.5, 0.0, 0.5, 1.0]
    packed, scale = quantize_symmetric(values, 4)
    restored = dequantize_symmetric(packed, scale)
    assert max(abs(a - b) for a, b in zip(values, restored, strict=True)) <= scale / 2


def test_block_selection_is_deterministic() -> None:
    keys = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    summaries = block_summaries(keys, 2)
    assert select_topk_blocks([1.0, 0.0], summaries, 1) == [(0, 1.0)]

