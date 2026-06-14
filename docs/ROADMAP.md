# Roadmap

## Phase 1: Baseline

- Measure Qwen2.5-1.5B decode at batch 1 and 4 across prompt lengths.
- Publish TTFT, ITL, output tokens/s, peak VRAM, power, and joules/token.
- Capture Nsight Compute counters for one generated-token kernel sequence.

## Phase 2: Software Hypothesis

- Add INT8 and INT4 blockwise KV storage.
- Add paged KV gather, QK scoring, and selective decode attention kernels.
- Evaluate traffic, latency, memory, attention recall, perplexity, and task quality.

## Phase 3: Hardware Primitive

- Verify the quantized block selector against randomized Python vectors.
- Synthesize the selector and publish utilization, frequency, and timing slack.
- Integrate a host-load protocol, selected IDs/scores, cycle count, and bytes read.

## Phase 4: Physical FPGA

- Program a supported board.
- Publish bitstream hash, clock, parity, raw latency, board power, and temperature.
- Recalibrate analytical energy assumptions against measured data.

## Phase 5: Commercial Validation

- Complete 30 structured customer interviews.
- Recruit one FPGA/ASIC advisor and one LLM inference advisor through technical review.
- Evaluate NSF I-Corps with a university partner.
- Consider a small Tiny Tapeout primitive only after FPGA validation.

