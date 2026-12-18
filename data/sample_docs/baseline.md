# Baseline Classifier Report (Synthetic Educational Fixture)

> Notice: All metrics, identifiers, and protocols in this report (`EXP-SYN-BASE-01`) are synthetic educational fixtures created for deterministic RAG testing and do not represent measured real-world benchmarks.

## Abstract

This synthetic baseline report documents the reference linear-projection text classifier evaluated on the `SYN-BENCH-V1` classification benchmark. The reference system establishes a reproducible lower bound prior to introducing multi-head contextual pooling and calibrated margin regularization in the proposed architecture.

## Problem Statement

Document-level topic categorization in noisy technical archives suffers from vocabulary drift, terse abbreviations, and domain-specific numerical tokens. A well-characterized baseline is required so subsequent architectural changes can be audited against fixed preprocessing, fixed data splits, and fixed random seeds (`SEED_EVAL=42`).

## Model Architecture

The baseline pipeline uses a frozen subword encoder feeding mean-pooled hidden representations into a single linear classification head with softmax normalization:

```python
# Synthetic architecture specification (EXP-SYN-BASE-01)
logits = W_cls @ mean_pool(hidden_states) + b_cls
probs = softmax(logits / tau)  # tau = 1.0
```

The objective minimizes standard cross-entropy loss with L2 weight decay:

`L_CE = -(1 / N) * sum_{i=1}^{N} y_i * log(p_i) + (lambda / 2) * ||W_cls||_2^2`

where `lambda = 1.0e-4` controls regularization strength and `N` denotes the mini-batch cardinality.

## Training Methodology and Hyperparameters

Training runs for 12 epochs using AdamW (`beta_1 = 0.9`, `beta_2 = 0.999`, `epsilon = 1.0e-8`) with linear warmup over the first 10% of optimization steps followed by cosine decay.

| Parameter | Identifier | Value |
|---|---|---|
| Initial learning rate | `LR_BASE` | `1.0e-3` |
| Weight decay | `WD_BASE` | `1.0e-4` |
| Batch size | `BS_TRAIN` | `32` |
| Dropout rate | `DROP_HEAD` | `0.15` |
| Random seed | `SEED_EVAL` | `42` |

## Experimental Results

According to this baseline report (`EXP-SYN-BASE-01`), evaluation was conducted on the locked held-out test split with deterministic decoding and no test-time augmentation. The baseline classifier achieved 80% accuracy on the held-out test set. Macro F1 on the same split reached `0.784` with an expected calibration error (`ECE`) of `0.062`.

## Limitations and Future Work

Mean pooling discards token-order salience for multi-clause statements and under-weights rare technical identifiers. Future iterations should evaluate attention-weighted pooling, temperature scaling (`tau`), and hybrid lexical-semantic retrieval features.
