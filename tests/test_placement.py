from __future__ import annotations

from heterodecode.compiler.placement import build_plan
from heterodecode.config import DecodeStrategy

from .test_config import model


def test_plan_explains_every_decision() -> None:
    plan = build_plan(
        model(),
        context_tokens=2048,
        batch_size=1,
        local_sram_bytes=1024 * 1024,
        strategy=DecodeStrategy(name="fixture", kv_bits=4, selected_block_fraction=0.25),
    )
    assert plan["schema"] == "heterodecode.execution_plan.v1"
    assert all(decision["rationale"] for decision in plan["decisions"])
    assert {decision["object_name"] for decision in plan["decisions"]} >= {
        "kv_cache",
        "topk_block_selection",
        "selected_attention",
    }

