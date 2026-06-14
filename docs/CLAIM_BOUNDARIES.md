# Claim Boundaries

## Measured

Only values produced on identified hardware with raw samples and environment
metadata are called measured. GPU timing and board-power telemetry are
machine-specific. FPGA timing and power remain unmeasured until a board is
connected and the published test procedure is completed.

## Projected

The following are analytical projections:

- logical bytes per output token;
- SRAM/HBM traffic under idealized placement;
- energy derived from configurable per-access assumptions;
- speed or energy estimates for unbuilt hardware.

Projected reductions do not establish DRAM transactions, cache hit rate,
occupancy, tensor-core use, silicon power, tokens per watt, yield, thermals, or
manufacturing feasibility.

## Quality

Synthetic attention similarity is not model perplexity or task accuracy.
Language-model quality claims require an identified model and dataset, baseline
scores, evaluation code, seeds, and raw outputs.

The checked Qwen2.5-1.5B-Instruct artifact meets those minimum identification
requirements for its small local fixture, but it is not a standard benchmark
suite. Its negative quality result applies to the implemented quantizer and
mean-key selector, not to every possible selective-attention policy.

## Prohibited Shortcuts

The project does not claim brain-level efficiency, consciousness, quantum
behavior, a fabricated analog chip, or superiority over an NVIDIA GPU based
only on an analytical model.
