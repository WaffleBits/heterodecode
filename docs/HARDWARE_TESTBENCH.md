# Hardware Test Bench

## Required Equipment

- FPGA board and documented board revision.
- Separate host with UART, USB, or Ethernet control.
- Stable configured clock.
- Whole-board power meter for coarse measurements.
- Optional rail-level instrumentation for stronger power claims.
- Temperature logging and a repeatable ambient setup.

## Experiment Record

Record the Git commit, bitstream hash, synthesis tool version, board model,
clock, supply voltage, ambient temperature, input-vector hash, number of trials,
raw latency samples, raw power samples, cycle counter, bytes-read counter, and
parity against the Python oracle.

## First Demo

1. Host loads one quantized query and cached key-block summaries.
2. FPGA computes relevance scores.
3. FPGA returns top-k block IDs, scores, cycle count, and bytes read.
4. Host compares every result with the Python oracle.
5. The benchmark repeats fixed and randomized vectors before timing begins.

No physical claims should be published from synthesis estimates alone.

