from __future__ import annotations

from heterodecode.config import DecodeStrategy, ModelConfig


def model() -> ModelConfig:
    return ModelConfig(
        name="fixture",
        parameter_count=1_000_000,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        vocab_size=1024,
    )


def test_head_dim() -> None:
    assert model().head_dim == 32


def test_strategy_validation() -> None:
    DecodeStrategy(name="valid", kv_bits=4, selected_block_fraction=0.25).validate()

