"""Measure autoregressive decode latency, memory, and board-power telemetry."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TelemetrySample:
    timestamp_seconds: float
    power_watts: float
    utilization_percent: float
    memory_used_mib: float
    temperature_celsius: float


class NvidiaSmiSampler:
    def __init__(self, interval_seconds: float = 0.1) -> None:
        self.interval_seconds = interval_seconds
        self.samples: list[TelemetrySample] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        command = [
            "nvidia-smi",
            "--query-gpu=power.draw,utilization.gpu,memory.used,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                output = subprocess.check_output(
                    command,
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                ).strip()
                first_gpu = output.splitlines()[0]
                power, utilization, memory, temperature = [
                    float(value.strip()) for value in first_gpu.split(",")
                ]
                self.samples.append(
                    TelemetrySample(
                        timestamp_seconds=time.time(),
                        power_watts=power,
                        utilization_percent=utilization,
                        memory_used_mib=memory,
                        temperature_celsius=temperature,
                    )
                )
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            self._stop.wait(self.interval_seconds)

    def start(self) -> None:
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self) -> list[TelemetrySample]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
        return self.samples


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _time_cuda_operation(torch: Any, operation: Any) -> tuple[Any, float]:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = operation()
    end.record()
    torch.cuda.synchronize()
    return result, float(start.elapsed_time(end))


def _telemetry_summary(samples: list[TelemetrySample], output_tokens: int, seconds: float) -> dict:
    if not samples:
        return {
            "available": False,
            "sample_count": 0,
            "joules_per_output_token": None,
        }
    power = [sample.power_watts for sample in samples]
    memory = [sample.memory_used_mib for sample in samples]
    utilization = [sample.utilization_percent for sample in samples]
    temperature = [sample.temperature_celsius for sample in samples]
    average_power = statistics.fmean(power)
    return {
        "available": True,
        "sample_count": len(samples),
        "samples": [asdict(sample) for sample in samples],
        "average_power_watts": average_power,
        "peak_power_watts": max(power),
        "average_utilization_percent": statistics.fmean(utilization),
        "peak_memory_used_mib": max(memory),
        "peak_temperature_celsius": max(temperature),
        "estimated_board_joules": average_power * seconds,
        "joules_per_output_token": average_power * seconds / output_tokens,
    }


def benchmark_case(
    torch: Any,
    model: Any,
    context_tokens: int,
    batch_size: int,
    output_tokens: int,
    seed: int,
    warmup_iterations: int,
    trial: int,
) -> dict[str, object]:
    if output_tokens < 2:
        raise ValueError("output_tokens must be at least 2")
    if warmup_iterations < 0:
        raise ValueError("warmup_iterations must be non-negative")
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    input_ids = torch.randint(
        low=100,
        high=model.config.vocab_size - 100,
        size=(batch_size, context_tokens),
        device="cuda",
        generator=generator,
    )

    if warmup_iterations:
        with torch.inference_mode():
            for _ in range(warmup_iterations):
                warm_prefill = model(input_ids=input_ids, use_cache=True)
                warm_token = warm_prefill.logits[:, -1:, :].argmax(dim=-1)
                model(
                    input_ids=warm_token,
                    past_key_values=warm_prefill.past_key_values,
                    use_cache=True,
                )
            torch.cuda.synchronize()
        del warm_prefill, warm_token
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sampler = NvidiaSmiSampler()
    sampler.start()
    wall_start = time.perf_counter()
    with torch.inference_mode():
        prefill, ttft_ms = _time_cuda_operation(
            torch,
            lambda: model(input_ids=input_ids, use_cache=True),
        )
        next_token = prefill.logits[:, -1:, :].argmax(dim=-1)
        cache = prefill.past_key_values
        inter_token_ms: list[float] = []
        generated = [next_token]

        for _ in range(output_tokens - 1):
            current_token = next_token
            current_cache = cache
            decoded, elapsed_ms = _time_cuda_operation(
                torch,
                lambda token=current_token, past=current_cache: model(
                    input_ids=token,
                    past_key_values=past,
                    use_cache=True,
                ),
            )
            inter_token_ms.append(elapsed_ms)
            next_token = decoded.logits[:, -1:, :].argmax(dim=-1)
            cache = decoded.past_key_values
            generated.append(next_token)

    wall_seconds = time.perf_counter() - wall_start
    samples = sampler.stop()
    delivered_tokens = output_tokens * batch_size
    decode_seconds = sum(inter_token_ms) / 1000
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()

    return {
        "context_tokens": context_tokens,
        "batch_size": batch_size,
        "trial": trial,
        "output_tokens_per_sequence": output_tokens,
        "delivered_output_tokens": delivered_tokens,
        "time_to_first_token_ms": ttft_ms,
        "inter_token_latency_ms": {
            "samples": len(inter_token_ms),
            "mean": statistics.fmean(inter_token_ms),
            "p50": _percentile(inter_token_ms, 0.50),
            "p95": _percentile(inter_token_ms, 0.95),
            "max": max(inter_token_ms),
            "samples_ms": inter_token_ms,
        },
        "decode_output_tokens_per_second": (
            (output_tokens - 1) * batch_size / decode_seconds if decode_seconds else 0
        ),
        "end_to_end_output_tokens_per_second": delivered_tokens / wall_seconds,
        "wall_seconds": wall_seconds,
        "peak_cuda_memory_allocated_bytes": peak_allocated,
        "peak_cuda_memory_reserved_bytes": peak_reserved,
        "telemetry": _telemetry_summary(samples, delivered_tokens, wall_seconds),
        "output_checksum": int(torch.cat(generated, dim=1).sum().item()),
    }


def build_report(args: argparse.Namespace) -> dict[str, object]:
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError("Install GPU dependencies with: pip install -e '.[gpu]'") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if args.trials <= 0:
        raise ValueError("trials must be positive")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=getattr(torch, args.dtype),
        attn_implementation=args.attention_backend,
    ).to("cuda")
    model.eval()

    cases: list[dict[str, object]] = []
    for context_tokens in args.contexts:
        for batch_size in args.batches:
            for output_tokens in args.output_tokens:
                for trial in range(args.trials):
                    try:
                        cases.append(
                            benchmark_case(
                                torch=torch,
                                model=model,
                                context_tokens=context_tokens,
                                batch_size=batch_size,
                                output_tokens=output_tokens,
                                seed=args.seed + trial,
                                warmup_iterations=args.warmup_iterations,
                                trial=trial,
                            )
                        )
                    except torch.OutOfMemoryError as exc:
                        cases.append(
                            {
                                "context_tokens": context_tokens,
                                "batch_size": batch_size,
                                "output_tokens_per_sequence": output_tokens,
                                "trial": trial,
                                "error": f"CUDA out of memory: {exc}",
                            }
                        )
                        torch.cuda.empty_cache()

    properties = torch.cuda.get_device_properties(0)
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "methodology": {
            "timing": "CUDA events around prefill and each single-token decode step",
            "time_to_first_token_scope": (
                "model forward only; model loading and tokenization excluded"
            ),
            "power": (
                "nvidia-smi board-power samples over prefill and decode; no idle-power subtraction"
            ),
            "output_selection": "deterministic greedy argmax",
            "attention_backend": args.attention_backend,
            "dtype": args.dtype,
            "seed": args.seed,
            "warmup_iterations_per_case": args.warmup_iterations,
            "trials_per_shape": args.trials,
        },
        "system": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0),
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "gpu_memory_bytes": properties.total_memory,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "transformers": transformers.__version__,
        },
        "cases": cases,
        "claim_boundary": (
            "Measurements apply only to the recorded machine, model, software stack, "
            "attention backend, and workload shapes."
        ),
    }


def _comma_separated_ints(value: str) -> list[int]:
    parsed = [int(item) for item in value.split(",")]
    if any(item <= 0 for item in parsed):
        raise argparse.ArgumentTypeError("values must be positive integers")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--contexts", type=_comma_separated_ints, default=[512, 2048])
    parser.add_argument("--batches", type=_comma_separated_ints, default=[1, 4])
    parser.add_argument("--output-tokens", type=_comma_separated_ints, default=[32, 128])
    parser.add_argument("--warmup-iterations", type=int, default=1)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--attention-backend", choices=("eager", "sdpa"), default="sdpa")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/gpu_decode_baseline.json"),
    )
    args = parser.parse_args(argv)

    try:
        report = build_report(args)
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}")
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(report['cases'])} GPU cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
