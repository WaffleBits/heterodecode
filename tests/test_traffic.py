from __future__ import annotations

from heterodecode.config import DecodeStrategy
from heterodecode.profiler.traffic import build_sweep, profile_case

from .test_config import model


def test_selective_quantized_strategy_reduces_logical_traffic() -> None:
    dense = profile_case(model(), DecodeStrategy(name="dense"), 2048, 1)
    selective = profile_case(
        model(),
        DecodeStrategy(
            name="selective",
            weight_bits=8,
            kv_bits=4,
            selected_block_fraction=0.25,
        ),
        2048,
        1,
    )
    assert selective.total_bytes_per_output_token < dense.total_bytes_per_output_token
    assert selective.reduction_vs_dense_fp16 > 1


def test_default_sweep_covers_context_and_batch_matrix() -> None:
    report = build_sweep(model(), [512, 2048], [1, 4])
    assert len(report["cases"]) == 20

