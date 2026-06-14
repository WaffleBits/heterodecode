# Methodology

## Traffic Model

The analytical profiler counts logical payload bytes:

- packed model weights, amortized over the batch;
- K and V scalars read for each selected cached token and layer;
- K and V written for the new token;
- compact block summaries read by the selector.

It excludes allocator metadata, cache-line overfetch, page tables, temporary
tensors, and hardware cache effects. Those require counter-based measurement.

## Quality Benchmark

The dependency-free benchmark runs two deterministic workloads. The
block-correlated case gives each block a latent center and tests the intended
locality assumption. The independent-random stress case intentionally removes
that locality and exposes selector failure. Both compare dense attention with
block selection after optional symmetric INT4 or INT8 quantization. Reported
metrics are averaged across seeds. This validates algorithm behavior; it is not
a perplexity claim.

The model-level quality runner registers a custom Qwen2 attention
implementation, applies per-vector symmetric INT4 or INT8 KV quantization, and
selects key blocks from mean-key summaries inside every attention layer. It
reports perplexity on `benchmarks/data/quality_corpus.txt` and multiple-choice
accuracy on `benchmarks/data/quality_tasks.json`. The fixture is deliberately
small and checked into the repository; it is stronger than a synthetic head
test but is not a standard benchmark-suite claim.

## GPU Baseline

The GPU runner loads an open-weight causal model and times prefill plus
single-token decode with CUDA events. TTFT excludes model loading and
tokenization. Board power is sampled with `nvidia-smi`; joules per token uses
average sampled power without subtracting idle power.

## Nsight Compute

Use a fixed kernel filter and launch count. Export raw CSV and `.ncu-rep` files.
At minimum record device-memory bytes, L1/L2 behavior, achieved occupancy, warp
stall reasons, and tensor-pipeline utilization when the metric exists on the
target architecture. Counter access must be enabled on the Windows host for
WSL2.

## Reproducibility Record

Every physical or GPU result should record:

- Git commit and dirty-tree status;
- model revision and input checksum;
- GPU or board model;
- driver, CUDA, PyTorch, Triton, and profiler versions;
- warmup and sample counts;
- clocks, voltage, ambient temperature, and trial count where available;
- raw latency, power, and correctness data.
