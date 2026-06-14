# GPU Kernels

Measured GPU kernel source remains in
[triton-kernel-lab](https://github.com/WaffleBits/triton-kernel-lab) so there is
one benchmark implementation and one regression history.

The decode suite includes:

- query-key dot product;
- paged KV gather;
- fused selected-row attention;
- fused residual-add plus RMSNorm;
- signed INT4 dequantization plus GEMV.

The flagship architecture consumes the checked JSON artifacts from that
repository. `docs/METHODOLOGY.md` and `docs/GPU_DECODE_BASELINE.md` define how
those measurements relate to the compiler, traffic model, and RTL.
