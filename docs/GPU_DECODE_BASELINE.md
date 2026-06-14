# GPU Decode Baseline

The checked `artifacts/gpu_decode_baseline.json` contains 24 measured runs on an
NVIDIA GeForce RTX 5070 Ti under WSL2. The software stack was PyTorch
2.12.0+cu130, Transformers 5.12.0, BF16 weights, SDPA attention, and greedy
single-token decoding of Qwen2.5-1.5B-Instruct.

Each shape has one warmup and three measured trials. TTFT covers model forward
time only. CUDA events measure prefill and each decode step. Board power is
sampled with `nvidia-smi` without idle-power subtraction, so joules per token is
an approximate board-level value. Raw latency and telemetry samples are
preserved in the JSON.

## Median Results

| Context | Batch | Output | TTFT | ITL p50 | Decode tok/s | Board W | J/output token | Peak reserved VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 32 | 26.99 ms | 9.86 ms | 78.7 | 104.4 | 1.258 | 3.29 GiB |
| 512 | 1 | 128 | 26.66 ms | 9.70 ms | 87.5 | 132.2 | 1.665 | 3.29 GiB |
| 512 | 4 | 32 | 86.00 ms | 10.86 ms | 354.4 | 157.4 | 0.566 | 3.89 GiB |
| 512 | 4 | 128 | 86.76 ms | 11.11 ms | 303.1 | 132.2 | 0.464 | 3.89 GiB |
| 2,048 | 1 | 32 | 89.56 ms | 9.66 ms | 99.6 | 163.7 | 2.161 | 3.89 GiB |
| 2,048 | 1 | 128 | 90.29 ms | 9.65 ms | 91.9 | 145.7 | 1.857 | 3.89 GiB |
| 2,048 | 4 | 32 | 357.34 ms | 11.44 ms | 318.8 | 203.1 | 1.230 | 6.17 GiB |
| 2,048 | 4 | 128 | 354.33 ms | 11.59 ms | 292.7 | 165.6 | 0.692 | 6.17 GiB |

The 128-token cases provide the more useful energy comparison because their
telemetry windows are longer. The 32-token cases remain useful for exposing
startup and sampling sensitivity.

## Reproduce

```bash
heterodecode-gpu-baseline \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --contexts 512,2048 \
  --batches 1,4 \
  --output-tokens 32,128 \
  --trials 3 \
  --output artifacts/gpu_decode_baseline.json
```

Longer 8,192 and 32,768-token GPU runs remain follow-up measurements. They are
already covered by the analytical traffic matrix.

Nsight Compute 2026.2 is installed separately because replay-based profiling
changes wall-clock behavior. Counter capture currently stops with
`ERR_NVGPUCTRPERM`: Windows host access to NVIDIA performance counters is
disabled. Enable NVIDIA Control Panel > Developer > Manage GPU Performance
Counters > Allow access to all users, then rerun the Nsight command. Until that
manual security-setting change is made, this project does not claim measured
DRAM transactions, cache hit rates, occupancy, or execution-pipeline
utilization.
