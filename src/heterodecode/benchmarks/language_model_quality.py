"""Evaluate quantized selective attention inside an identified causal model."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AttentionPolicy:
    name: str
    kv_bits: int
    selected_block_fraction: float
    block_size: int = 32

    def validate(self) -> None:
        if self.kv_bits not in {4, 8, 16}:
            raise ValueError("kv_bits must be 4, 8, or 16")
        if not 0 < self.selected_block_fraction <= 1:
            raise ValueError("selected_block_fraction must be within (0, 1]")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")


def summarize_quality(
    baseline_perplexity: float,
    candidate_perplexity: float,
    baseline_accuracy: float,
    candidate_accuracy: float,
) -> dict[str, float]:
    return {
        "perplexity_increase_percent": round(
            (candidate_perplexity / baseline_perplexity - 1) * 100,
            6,
        ),
        "task_accuracy_delta": round(candidate_accuracy - baseline_accuracy, 6),
    }


def _quantize_dequantize(tensor: Any, bits: int) -> Any:
    if bits == 16:
        return tensor
    bound = (1 << (bits - 1)) - 1
    values = tensor.float()
    scale = (values.abs().amax(dim=-1, keepdim=True) / bound).clamp_min(1e-8)
    quantized = (values / scale).round().clamp(-bound, bound)
    return (quantized * scale).to(tensor.dtype)


def selective_attention_forward(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any | None,
    scaling: float,
    dropout: float = 0.0,
    **_: Any,
) -> tuple[Any, Any]:
    import torch
    from torch import nn
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv

    bits = int(module.config.heterodecode_kv_bits)
    fraction = float(module.config.heterodecode_selected_block_fraction)
    block_size = int(module.config.heterodecode_block_size)
    key_states = repeat_kv(
        _quantize_dequantize(key, bits),
        module.num_key_value_groups,
    )
    value_states = repeat_kv(
        _quantize_dequantize(value, bits),
        module.num_key_value_groups,
    )
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling

    key_tokens = key_states.shape[-2]
    query_tokens = query.shape[-2]
    block_count = math.ceil(key_tokens / block_size)
    selected_block_count = max(1, math.ceil(block_count * fraction))
    if selected_block_count < block_count:
        padding = block_count * block_size - key_tokens
        padded_keys = nn.functional.pad(key_states, (0, 0, 0, padding))
        summaries = padded_keys.reshape(
            *key_states.shape[:-2],
            block_count,
            block_size,
            key_states.shape[-1],
        ).mean(dim=-2)
        summary_scores = torch.einsum(
            "bhqd,bhkd->bhqk",
            query.float(),
            summaries.float(),
        )
        query_positions = (
            torch.arange(query_tokens, device=query.device) + key_tokens - query_tokens
        )
        block_starts = torch.arange(block_count, device=query.device) * block_size
        available = block_starts[None, :] <= query_positions[:, None]
        summary_scores = summary_scores.masked_fill(
            ~available[None, None, :, :],
            torch.finfo(summary_scores.dtype).min,
        )
        selected_indices = summary_scores.topk(
            selected_block_count,
            dim=-1,
        ).indices
        selected_blocks = torch.zeros_like(summary_scores, dtype=torch.bool)
        selected_blocks.scatter_(-1, selected_indices, True)
        selected_tokens = selected_blocks.repeat_interleave(block_size, dim=-1)[
            ..., :key_tokens
        ]
        attn_weights = attn_weights.masked_fill(
            ~selected_tokens,
            torch.finfo(attn_weights.dtype).min,
        )

    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = nn.functional.softmax(
        attn_weights,
        dim=-1,
        dtype=torch.float32,
    ).to(query.dtype)
    attn_weights = nn.functional.dropout(
        attn_weights,
        p=dropout,
        training=module.training,
    )
    output = torch.matmul(attn_weights, value_states)
    return output.transpose(1, 2).contiguous(), attn_weights


def _configure_policy(model: Any, policy: AttentionPolicy | None) -> None:
    from transformers.models.qwen2.modeling_qwen2 import (
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
    )

    model.config._attn_implementation = "eager"
    if policy is None:
        ALL_ATTENTION_FUNCTIONS["eager"] = eager_attention_forward
        return
    policy.validate()
    ALL_ATTENTION_FUNCTIONS["eager"] = selective_attention_forward
    model.config.heterodecode_kv_bits = policy.kv_bits
    model.config.heterodecode_selected_block_fraction = (
        policy.selected_block_fraction
    )
    model.config.heterodecode_block_size = policy.block_size


def _evaluate_perplexity(
    model: Any,
    tokenizer: Any,
    corpus: str,
    sequence_length: int,
    max_windows: int,
) -> tuple[float, int]:
    import torch

    token_ids = tokenizer(
        corpus,
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids[0]
    losses: list[float] = []
    token_count = 0
    for start in range(0, len(token_ids) - 1, sequence_length):
        window = token_ids[start : start + sequence_length]
        if len(window) < 2:
            break
        inputs = window.unsqueeze(0).to(model.device)
        with torch.inference_mode():
            loss = model(
                input_ids=inputs,
                labels=inputs,
                use_cache=False,
            ).loss
        predicted_tokens = len(window) - 1
        losses.append(float(loss) * predicted_tokens)
        token_count += predicted_tokens
        if len(losses) >= max_windows:
            break
    if not token_count:
        raise ValueError("corpus did not contain enough tokens")
    return math.exp(sum(losses) / token_count), token_count


def _evaluate_tasks(model: Any, tokenizer: Any, tasks: list[dict[str, Any]]) -> dict:
    import torch

    encoded: list[tuple[int, int, list[int], int]] = []
    for task_index, task in enumerate(tasks):
        prompt_ids = tokenizer(
            task["prompt"],
            add_special_tokens=False,
        ).input_ids
        for choice_index, choice in enumerate(task["choices"]):
            choice_ids = tokenizer(choice, add_special_tokens=False).input_ids
            encoded.append(
                (
                    task_index,
                    choice_index,
                    prompt_ids + choice_ids,
                    len(prompt_ids),
                )
            )

    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    max_length = max(len(item[2]) for item in encoded)
    input_ids = torch.full(
        (len(encoded), max_length),
        pad_id,
        dtype=torch.long,
        device=model.device,
    )
    attention_mask = torch.zeros_like(input_ids)
    for row, (_, _, ids, _) in enumerate(encoded):
        input_ids[row, : len(ids)] = torch.tensor(ids, device=model.device)
        attention_mask[row, : len(ids)] = 1

    with torch.inference_mode():
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits.float()
    log_probabilities = logits.log_softmax(dim=-1)
    scores: dict[int, list[tuple[int, float]]] = {}
    for row, (task_index, choice_index, ids, prompt_length) in enumerate(encoded):
        score = 0.0
        for token_position in range(prompt_length, len(ids)):
            score += float(
                log_probabilities[
                    row,
                    token_position - 1,
                    ids[token_position],
                ]
            )
        scores.setdefault(task_index, []).append((choice_index, score))

    details = []
    correct = 0
    for task_index, task in enumerate(tasks):
        predicted = max(scores[task_index], key=lambda item: item[1])[0]
        expected = int(task["answer"])
        correct += int(predicted == expected)
        details.append(
            {
                "id": task["id"],
                "predicted_choice": predicted,
                "expected_choice": expected,
                "correct": predicted == expected,
            }
        )
    return {
        "correct": correct,
        "total": len(tasks),
        "accuracy": correct / len(tasks),
        "details": details,
    }


def run_evaluation(
    model_name: str,
    corpus_path: Path,
    tasks_path: Path,
    sequence_length: int,
    max_windows: int,
    selected_fractions: tuple[float, ...],
    block_size: int,
) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to("cuda")
    model.eval()
    corpus = corpus_path.read_text(encoding="utf-8")
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    policies = [
        None,
        AttentionPolicy("dense-int16-parity", 16, 1.0, block_size),
        AttentionPolicy("dense-int8-kv", 8, 1.0, block_size),
        AttentionPolicy("dense-int4-kv", 4, 1.0, block_size),
    ]
    for fraction in selected_fractions:
        percentage = round(fraction * 100)
        policies.extend(
            [
                AttentionPolicy(
                    f"selective-int8-kv-{percentage}pct",
                    8,
                    fraction,
                    block_size,
                ),
                AttentionPolicy(
                    f"selective-int4-kv-{percentage}pct",
                    4,
                    fraction,
                    block_size,
                ),
            ]
        )
    cases = []
    for policy in policies:
        _configure_policy(model, policy)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        perplexity, evaluated_tokens = _evaluate_perplexity(
            model,
            tokenizer,
            corpus,
            sequence_length,
            max_windows,
        )
        task_result = _evaluate_tasks(model, tokenizer, tasks)
        torch.cuda.synchronize()
        cases.append(
            {
                "policy": "dense-bfloat16" if policy is None else policy.name,
                "configuration": None if policy is None else asdict(policy),
                "perplexity": perplexity,
                "evaluated_tokens": evaluated_tokens,
                "task_accuracy": task_result["accuracy"],
                "task_correct": task_result["correct"],
                "task_total": task_result["total"],
                "task_details": task_result["details"],
                "elapsed_seconds": time.perf_counter() - started,
                "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
            }
        )

    baseline = cases[0]
    for case in cases:
        case["quality_delta"] = summarize_quality(
            baseline["perplexity"],
            case["perplexity"],
            baseline["task_accuracy"],
            case["task_accuracy"],
        )
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "corpus": str(corpus_path),
        "tasks": str(tasks_path),
        "sequence_length": sequence_length,
        "max_windows": max_windows,
        "system": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
        },
        "cases": cases,
        "claim_boundary": (
            "This is model-level evidence on a small checked corpus and task fixture, "
            "not a standard benchmark-suite or production-quality claim."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("benchmarks/data/quality_corpus.txt"),
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path("benchmarks/data/quality_tasks.json"),
    )
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--max-windows", type=int, default=2)
    parser.add_argument("--selected-block-fractions", default="0.25,0.5,0.75")
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/language_model_quality.json"),
    )
    args = parser.parse_args(argv)
    report = run_evaluation(
        args.model,
        args.corpus,
        args.tasks,
        args.sequence_length,
        args.max_windows,
        tuple(float(value) for value in args.selected_block_fractions.split(",")),
        args.block_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(report['cases'])} model-quality cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
