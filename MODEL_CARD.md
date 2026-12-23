# Model Card: MAGI-RM

## Status

This repository contains code and data for a dual-head reward model. **No trained weights and no evaluation results are released.** Code before the December 2026 fix pooled the same vector for every input, so models produced with it are not usable.

## Architecture

- Encoder: OPT-1.3B, frozen in the default config (`freeze_base: true`).
- Pooling: hidden state of the last attended token.
- ORM head: two-layer MLP, one logit per solution.
- PRM head: two-layer MLP, 15 step logits from the same pooled vector.
- Loss: outcome BCE, step-level PRM loss, product PRM loss and an ORM/PRM consistency term; weights are in `configs/rm_train_config.yaml`. PRM terms use only rows that have step labels.

## Data

GSM8K-derived solution chains generated and labeled with LLMs (the collection and relabeling scripts call GPT-4o-mini). This repository records no human annotation step.

| Split | Chains | ORM positive-label ratio | Mean PRM step score |
|-------|--------|--------------------------|---------------------|
| train | 4,679 | 0.754 | 0.796 |
| val   | 549   | 0.730 | 0.782 |
| test  | 573   | 0.756 | 0.781 |

## Limitations

- **ORM labels do not measure answer correctness.** They come from an LLM judge asked to be strict about reasoning. Among rows with a bare numeric final answer, 23.2% (train), 22.0% (val) and 22.4% (test) disagree with the gold answer (`scripts/check_orm_labels.py`).
- Step scores are LLM judgments and have not been validated against human ratings.
- The input is the solution chain without the question.
- Step scores come from one pooled vector, so the PRM head has no explicit alignment to step positions.
- Math word problems only. No safety or bias evaluation.
- The fixed pipeline has not been run on a GPU with OPT-1.3B.

## Intended use

Code study and experimentation. Not for production scoring or for RLHF reward signals.

## License

Code: MIT (see `LICENCE`). The base model (OPT) and GSM8K have their own terms.
