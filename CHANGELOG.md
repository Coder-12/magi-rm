# Changelog

## December 2026

Fixed:
- Pooling returned the same vector for every input with OPT (BOS and EOS share one id).
- ORM-only rows entered PRM losses, the consistency term and PRM metrics.
- Backward failed on a float16/float32 mix (seen on CPU).
- EMA used a fixed decay, so early validation ran on mostly untrained heads; validation loss used ramped weights; non-finite batches crashed instead of being skipped; DDP early stopping did not stop all ranks and rank 0 validated only its shard.
- Startup crashed without two GPUs; long inputs lost their end; the second trainer failed to import.

Added: regression tests, `scripts/check_orm_labels.py`, CPU fallback, `psutil` requirement.

Removed: performance figures and feature descriptions that no committed run or code supported.

## 1.0.0 (2025)

Initial public version: dual-head model, training and evaluation code, GSM8K-derived labeled chains.
