# Language-Model Quality

`artifacts/language_model_quality.json` evaluates
Qwen2.5-1.5B-Instruct on a checked 423-token corpus and six checked
multiple-choice retrieval prompts. The custom Qwen2 attention path applies
per-vector symmetric KV quantization and block selection inside every attention
layer.

The dense INT16 parity case matches the Transformers eager baseline exactly.
This validates the custom attention path before quantization or selection is
introduced.

| Policy | Perplexity | Change | Task accuracy |
|---|---:|---:|---:|
| Dense BF16 baseline | 77.17 | 0.00% | 6/6 |
| Dense INT8 KV | 81.33 | +5.39% | 6/6 |
| Dense INT4 KV | 30,982.79 | +40,047.69% | 5/6 |
| INT8 KV, 75% blocks | 88.10 | +14.16% | 6/6 |
| INT8 KV, 50% blocks | 105.15 | +36.25% | 6/6 |
| INT8 KV, 25% blocks | 275.17 | +256.57% | 5/6 |
| INT4 KV, 25% blocks | 29,957.10 | +38,718.59% | 3/6 |

## Interpretation

The current mean-key block predictor does not satisfy the project hypothesis on
this fixture. Even INT8 KV with 75% of blocks retained increases perplexity by
14.16%. INT4 KV is unusable under this simple per-vector quantizer.

This negative result narrows the next work:

- preserve recent and sink tokens independently of learned relevance;
- evaluate per-channel and grouped KV quantization;
- train or calibrate the block predictor on model attention traces;
- expand to standard perplexity and downstream-task suites before making a
  quality-retention claim.

The six tasks are too small for a general accuracy claim. They provide a checked
cross-block retrieval sanity test, while perplexity is the more sensitive result
in this artifact.

## Reproduce

```bash
heterodecode-lm-quality \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --sequence-length 256 \
  --max-windows 2 \
  --selected-block-fractions 0.25,0.5,0.75 \
  --output artifacts/language_model_quality.json
```
