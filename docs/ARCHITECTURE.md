# Architecture

## Objective

HeteroDecode minimizes logical bytes moved per generated token. The first design
target is batch-1 to batch-4 autoregressive decode, where matrix-vector
operations and KV reads underutilize wide GPU execution resources.

## Data Path

1. Keep residual vectors and compact KV block summaries in local SRAM.
2. Score each block summary with a quantized query dot product.
3. Maintain top-k block IDs and scores as a stream, without a full sort.
4. Gather only selected quantized K/V blocks from external memory.
5. Compute exact attention over selected tokens.
6. Fuse residual addition, RMSNorm, and low-precision dequantization where an
   intermediate write would otherwise cross the memory hierarchy.

## Placement Domains

- `external_memory`: packed weights and the complete paged KV cache.
- `local_sram`: active weight tiles, residual vectors, partial reductions, and
  KV block summaries when capacity permits.
- `kv_selector_engine`: quantized summary scoring and streaming top-k.
- `digital_matrix_vector_engine`: projections, MLP, and selected exact attention.
- `fused_vector_engine`: residual, normalization, activation, and conversion.
- `gpu`: measured software baseline and early kernel experimentation.

Analog weight arrays are not on the critical path. They remain an optional
research backend for operators that pass model-level error-sensitivity tests.

## Contract

`heterodecode.execution_plan.v1` records model, workload, hardware capacity,
strategy, state location, operator location, object size, and a rationale for
every decision. RTL and FPGA implementations consume fixed dimensions derived
from the same model assumptions.

