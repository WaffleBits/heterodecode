# HeteroDecode

[![CI](https://github.com/WaffleBits/heterodecode/actions/workflows/ci.yml/badge.svg)](https://github.com/WaffleBits/heterodecode/actions/workflows/ci.yml)

HeteroDecode is a memory-centric LLM decode accelerator research platform. Its
testable hypothesis is:

> Selective KV-cache access plus fused low-precision decode operations can
> reduce bytes moved per output token without materially degrading model quality.

The repository connects analytical traffic modeling, explainable compiler
placement, GPU measurements, selective-attention quality experiments,
synthesizable RTL, and an FPGA integration path through one versioned execution
plan.

```mermaid
flowchart LR
    M["Model config"] --> P["Decode traffic profiler"]
    M --> C["Placement compiler"]
    P --> C
    C --> E["Execution plan v1"]
    E --> K["GPU kernels"]
    E --> R["KV selector RTL"]
    R --> F["FPGA top"]
    K --> B["Measured GPU baseline"]
    F --> H["Physical measurements"]
    Q["Quality benchmark"] --> P
```

## Current Evidence

- A reproducible logical traffic matrix for contexts 512, 2,048, 8,192, and
  32,768 at batch sizes 1, 4, and 16.
- INT4, INT8, and FP16 KV capacity and read-traffic models.
- A blockwise relevance predictor evaluated against dense attention with
  attention-mass recall, top-token recall, output cosine similarity, normalized
  RMSE, and traffic reduction.
- An explainable state/operator placement compiler that prioritizes bytes moved
  per output token.
- A GPU runner for TTFT, inter-token latency, output throughput, peak VRAM,
  sampled board power, and estimated joules per output token.
- Synthesizable quantized dot-product, streaming top-k, selector, and performance
  counter RTL with a Python oracle and randomized test vectors.
- Synthesizable packed INT4 dot-product and attention value-accumulation
  primitives with self-checking RTL testbenches.

The checked RTX 5070 Ti baseline contains 24 measurements: three trials for
each combination of 512/2,048-token contexts, batch 1/4, and 32/128 generated
tokens. For the longer 128-token cases, median decode throughput ranges from
87.5 output tokens/s at context 512, batch 1 to 303.1 output tokens/s at batch
4. Median peak reserved VRAM ranges from 3.29 GiB to 6.17 GiB.

The synthetic selective-attention benchmark deliberately includes a favorable
block-correlated workload and an independent-random stress case. At 25% block
selection and INT4 KV values, the favorable case preserves 99.98% of attention
mass with 0.9993 output cosine similarity; the stress case preserves only
29.57% of attention mass with 0.5565 cosine similarity. This is evidence of
where the predictor can and cannot work, not a language-model accuracy claim.

The model-level Qwen2.5-1.5B-Instruct experiment is less favorable. Dense INT8
KV increases perplexity by 5.39%. The current mean-key selector increases
perplexity by 14.16% even when retaining 75% of blocks, and by 256.57% when
retaining 25%. INT4 KV fails badly under the tested per-vector quantizer. The
current selector therefore does **not** yet satisfy the repository hypothesis.
See [Language-Model Quality](docs/LANGUAGE_MODEL_QUALITY.md).

Measured artifacts are labeled as measurements. Traffic and energy models are
labeled as projections. See [Claim Boundaries](docs/CLAIM_BOUNDARIES.md).

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

heterodecode-profile
heterodecode-place
heterodecode-quality
heterodecode-lm-quality
pytest
```

GPU measurements require Linux or WSL2, an NVIDIA GPU, and the optional stack:

```bash
python -m pip install -e ".[gpu,dev]"
heterodecode-gpu-baseline \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --contexts 512,2048 \
  --batches 1,4 \
  --output-tokens 32,128
```

## Repository Map

- `models/`: checked model metadata and small fixtures.
- `src/heterodecode/profiler/`: decode traffic and GPU telemetry.
- `src/heterodecode/memory/`: KV-cache capacity, quantization, and block selection.
- `src/heterodecode/compiler/`: explainable operator/state placement.
- `src/heterodecode/benchmarks/`: quality and measured GPU runners.
- `kernels/`: decode-kernel manifest and links to the measured Triton source.
- `rtl/`: quantized scoring, top-k selection, and counters.
- `fpga/`: board top, host protocol, constraints, and measurement scripts.
- `artifacts/`: checked machine-readable reports.
- `docs/`: architecture, methodology, limitations, hardware test plan, and
  commercialization work.

## Related Repositories

- [triton-kernel-lab](https://github.com/WaffleBits/triton-kernel-lab): focused,
  correctness-first GPU kernel measurements.
- [triton-inference-benchmark](https://github.com/WaffleBits/triton-inference-benchmark):
  serving load generation, telemetry, and cost modeling.
- The HeteroCore repositories remain research components for ONNX import,
  analog sensitivity, memory modeling, RTL infrastructure, and FPGA builds.

## Project Status

Software and RTL simulation are executable now. Physical FPGA timing, board
power, and bitstream evidence require a connected FPGA board; none is currently
attached to the development machine. Nsight Compute 2026.2 is installed in
WSL2, but Windows host access to GPU performance counters remains disabled; no
counter-derived DRAM, cache, occupancy, or utilization claims are made.
