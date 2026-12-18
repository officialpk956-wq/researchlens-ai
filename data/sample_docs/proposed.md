# Proposed Classifier Report (Synthetic Educational Fixture)

> Notice: All metrics, identifiers, and protocols in this report (`EXP-SYN-PROP-02`) are synthetic educational fixtures created for deterministic RAG testing and do not represent measured real-world benchmarks.

## Abstract

This synthetic report describes the proposed attention-pooled classifier (`EXP-SYN-PROP-02`) designed to address the sequence-salience bottlenecks observed in `EXP-SYN-BASE-01`. The proposed model retains the exact evaluation split, tokenizer vocabulary, and random seed (`SEED_EVAL=42`) to ensure a controlled comparison against the baseline report.

## Model Architecture

Rather than uniform mean pooling, the proposed classifier introduces a two-layer gated attention pooling block followed by residual layer normalization and cosine-margin classification:

```python
# Synthetic architecture specification (EXP-SYN-PROP-02)
weights = softmax(v_att @ tanh(W_att @ hidden_states.T))
pooled = weights @ hidden_states
logits = scale_s * cosine_sim(normalize(pooled), normalize(W_cls))
```

The training objective combines label-smoothed cross-entropy (`alpha = 0.05`) with cosine-margin regularization (`m = 0.15`, `scale_s = 16.0`):

`L_total = (1 - alpha) * L_margin(logits, y) + alpha * H(u, p) + (lambda / 2) * ||theta||_2^2`

## Training Methodology and Hyperparameters

Optimization uses AdamW with decoupled weight decay (`WD_PROP = 2.5e-4`), gradient clipping at `||g||_2 <= 1.0`, and cosine annealing across 15 epochs.

| Parameter | Identifier | Value |
|---|---|---|
| Initial learning rate | `LR_PROP` | `5.0e-4` |
| Weight decay | `WD_PROP` | `2.5e-4` |
| Label smoothing | `ALPHA_LS` | `0.05` |
| Margin penalty | `MARGIN_M` | `0.15` |
| Batch size | `BS_TRAIN` | `32` |
| Random seed | `SEED_EVAL` | `42` |

## Experimental Results

In this proposed model report (`EXP-SYN-PROP-02`), relative improvement comparisons use the identical held-out evaluation protocol from the baseline report. The proposed classifier achieved 90% accuracy on the same held-out test set. Macro F1 rose to `0.891`, and expected calibration error (`ECE`) decreased to `0.031`.

## Limitations and Future Work

The gated attention head increases inference latency by approximately `1.4 ms` per document on CPU (`AMD64-CPU-REF`) and requires careful tuning of `MARGIN_M` when class imbalance exceeds `10:1`. Future work will explore knowledge distillation into a compact student encoder and cross-domain generalization checks.
