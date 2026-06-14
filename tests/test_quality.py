from __future__ import annotations

from heterodecode.benchmarks.language_model_quality import (
    AttentionPolicy,
    summarize_quality,
)
from heterodecode.benchmarks.selective_attention import evaluate_trial


def test_dense_fp16_selector_matches_dense_attention() -> None:
    result = evaluate_trial(
        seed=17,
        context_tokens=64,
        head_dim=16,
        value_dim=16,
        block_size=8,
        top_k=8,
        kv_bits=16,
    )
    assert result["output_cosine_similarity"] > 0.999999
    assert result["output_normalized_rmse"] < 1e-12
    assert result["attention_mass_recall"] > 0.999999


def test_language_model_quality_summary_and_policy_validation() -> None:
    policy = AttentionPolicy("test", 4, 0.25)
    policy.validate()
    summary = summarize_quality(10.0, 11.0, 0.8, 0.75)
    assert summary["perplexity_increase_percent"] == 10.0
    assert summary["task_accuracy_delta"] == -0.05
