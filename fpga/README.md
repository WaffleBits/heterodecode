# FPGA Integration

`heterodecode_fpga_top.sv` exposes a deliberately simple host-load interface:

- assert `load_valid`;
- select query or key summary with `load_is_query`;
- provide block ID, dimension, and one signed quantized scalar;
- pulse `start` after all data is loaded;
- read top-k IDs, scores, selected count, cycles, and bytes read when `done` pulses.

The interface is suitable for a UART, USB FIFO, AXI-Lite, or Ethernet wrapper
without changing the selector. The checked testbench loads the same way a host
would and verifies exact parity.

Physical constraints and a board-specific transport are intentionally separated
because no supported FPGA board is currently connected. Board timing and power
must not be inferred from RTL simulation.

