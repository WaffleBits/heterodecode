"""Shared model and decode strategy configuration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    name: str
    parameter_count: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    vocab_size: int

    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        fields = cls.__dataclass_fields__
        return cls(**{name: data[name] for name in fields})

    @property
    def head_dim(self) -> int:
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        return self.hidden_size // self.num_attention_heads

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


@dataclass(frozen=True)
class DecodeStrategy:
    name: str
    weight_bits: int = 16
    kv_bits: int = 16
    block_size: int = 64
    selected_block_fraction: float = 1.0
    summary_bits: int = 8
    summary_dimensions: int = 32

    def validate(self) -> None:
        if self.weight_bits not in {4, 8, 16}:
            raise ValueError("weight_bits must be 4, 8, or 16")
        if self.kv_bits not in {4, 8, 16}:
            raise ValueError("kv_bits must be 4, 8, or 16")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if not 0 < self.selected_block_fraction <= 1:
            raise ValueError("selected_block_fraction must be in (0, 1]")
        if self.summary_bits not in {4, 8, 16}:
            raise ValueError("summary_bits must be 4, 8, or 16")
        if self.summary_dimensions <= 0:
            raise ValueError("summary_dimensions must be positive")

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)
