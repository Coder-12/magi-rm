# MAGI-RM — Dual-Head Reward Modeling for LLM Reasoning

```
███╗   ███╗ █████╗  ██████╗ ██╗      ██████╗ ███╗   ███╗
████╗ ████║██╔══██╗██╔════╝ ██║      ██╔══██╗████╗ ████║
██╔████╔██║███████║██║  ███╗██║█████╗██████╔╝██╔████╔██║
██║╚██╔╝██║██╔══██║██║   ██║██║╚════╝██╔══██╗██║╚██╔╝██║
██║ ╚═╝ ██║██║  ██║╚██████╔╝██║      ██║  ██║██║ ╚═╝ ██║
╚═╝     ╚═╝╚═╝  ╚═╝ ╚═════╝ ╚═╝      ╚═╝  ╚═╝╚═╝     ╚═╝
```

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/status-experimental-orange.svg)](./README.md)

MAGI-RM is a research pipeline for reward modeling of LLM reasoning chains. A single shared encoder feeds two heads: a solution-level **Outcome Reward Model (ORM)** that predicts whether a complete solution is correct, and a step-level **Process Reward Model (PRM)** that scores each reasoning step (up to 15). The training code (`src/training/training_dual_rm.py`) supports gradient checkpointing, fp16 mixed precision, optional EMA, DDP and weight reload; the data is a GSM8K-derived set of LLM-labeled reasoning chains.

> **Status: experimental.** This repository reports no trained-model results (see [Results](#results)).

## Read first: fixed defects and open limits

**Fixed in December 2026.** Code before this fix cannot produce a meaningful reward model:

- **Pooling.** For OPT, BOS and EOS are the same token. The "EOS" pooling therefore picked the first token, so both heads received the same vector for every input. Any model or score produced with the earlier code should be discarded.
- **Loss and metrics.** ORM-only rows (which have no step labels) diluted the PRM losses and PRM metrics, and the consistency term pushed their outcome probability toward zero.
- **Trainer.** The backward step failed on a float16/float32 mix in a CPU run; validation used averaged (EMA) weights that in early epochs were mostly the random initial heads; validation loss was not comparable across epochs.

The fixed pipeline has been run end to end on CPU with a tiny random-weight OPT model. **It has not been rerun on a GPU with OPT-1.3B**, so there are no results after the fix.

**Open limits:**

- **ORM labels are LLM-judge verdicts, not answer checks.** Among training rows whose final answer is a bare number, 924 of 3,987 (23.2%) disagree with the GSM8K gold answer (val 22.0%, test 22.4%). Reproduce with `python scripts/check_orm_labels.py`. Do not treat the ORM label as outcome correctness without relabeling.
- The model input is the solution chain only; the question is not included.
- All step scores are predicted from one pooled vector, not from per-step positions.
- Reload restores weights (and the optimizer if it was saved), not the epoch, step count or scheduler.

## Quick start

```bash
git clone https://github.com/Coder-12/magi-rm.git && cd magi-rm
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # requires Python >= 3.10
pip install pytest matplotlib                         # needed only by the tests

# Regression tests (CPU, no downloads)
pytest tests/test_regressions.py

# Smoke tests: loss forward/backward and gradient balance
python tests/test_prm_orm_loss_smoke.py && python tests/test_prm_orm_loss_smoke_extended.py
```

The two smoke tests are standalone scripts that run at import time and contain no `test_*` functions; run them directly as above. The extended script rewrites the three PNGs in `tests/`.

Train (needs a GPU and the base model path set in the config):

```bash
python src/training/training_dual_rm.py configs/rm_train_config.yaml
```

## Results

No model-evaluation metrics (accuracy, AUC, step MSE, correlation) are reported: `runs/*/metrics.jsonl` hold only a creation timestamp. What is committed is the dataset split summary:

| Split | Records | ORM positive-label ratio | Mean PRM step score |
|-------|---------|--------------------------|---------------------|
| train | 4,679 | 0.754 | 0.796 |
| val   | 549   | 0.730 | 0.782 |
| test  | 573   | 0.756 | 0.781 |

Source: [`data/processed/split_summary.json`](./data/processed/split_summary.json) (record counts match `wc -l` on `data/processed/orm_{train,val,test}.jsonl`).

---

## Key features

- Dual-head model with a shared encoder, ORM head and PRM head: [`src/models/dual_head_rm.py`](./src/models/dual_head_rm.py)
- Gradient checkpointing, fp16 mixed precision, optional EMA (`use_ema` in [`configs/rm_train_config.yaml`](./configs/rm_train_config.yaml))
- DDP support and Accelerate config: [`src/training/training_dual_rm.py`](./src/training/training_dual_rm.py), [`configs/accelerate_config.yaml`](./configs/accelerate_config.yaml)
- Weight reload from a checkpoint (`resume_from`)
- Dataset QC reports in [`data/qc/`](./data/qc) and split integrity reports in [`data/processed/`](./data/processed)

## Repository structure

```
magi-rm/
├── src/            # models/, training/, data/, losses/, utils/
├── configs/        # training and Accelerate configs
├── scripts/        # data collection, labeling, QC
├── data/           # collected chains, splits, processed ORM/PRM sets, QC reports
├── runs/           # run metadata (config/env)
├── tests/          # CPU regression and smoke tests
├── MODEL_CARD.md  USAGE.md  CHANGELOG.md
└── LICENCE         # MIT
```

---

## 📚 Citation

If you use MAGI-RM in your research, please cite:

```bibtex
@software{mishra2025magirm,
  author = {Mishra, Aklesh},
  title = {MAGI-RM: Dual-Head Reward Modeling for LLM Reasoning},
  year = {2025},
  url = {https://github.com/Coder-12/magi-rm},
  note = {Research-grade reward modeling with dual-head architecture}
}
```

---

## 🤝 Contributing

Contributions are welcome! Please see [`CONTRIBUTING.md`](./CONTRIBUTING.md) for guidelines.

**Areas for Contribution:**
- Additional evaluation benchmarks
- Alternative base model architectures
- Dataset augmentation strategies
- Inference optimization techniques
- Documentation improvements

---

## 📄 License & Ethics

**License:** MIT License (see [`LICENCE`](./LICENCE))

**Ethical Considerations:**
- Review [`MODEL_CARD.md`](./MODEL_CARD.md) for intended use cases and limitations
- See [`SECURITY.md`](./SECURITY.md) for safety guidelines and responsible disclosure
- This model is designed for research purposes and requires careful evaluation before production deployment
- Consider potential biases inherited from base models and training data

---

## 📞 Contact & Acknowledgments

**Lead Developer:** Aklesh Mishra  
**Contact:** Via [GitHub profile](https://github.com/Coder-12)

**Acknowledgments:**  
This work builds on excellent open-source foundations:
- [Hugging Face Transformers](https://huggingface.co/transformers/) for model implementations
- [PyTorch](https://pytorch.org/) for deep learning infrastructure
- [GSM8K](https://github.com/openai/grade-school-math) for dataset inspiration
- The broader ML research community for insights on reward modeling

---

## 📖 Additional Resources

- **[MODEL_CARD.md](./MODEL_CARD.md)** — Architecture, data, labels and limitations
- **[USAGE.md](./USAGE.md)** — Commands for testing, training and loading a checkpoint
- **[CONTRIBUTING.md](./CONTRIBUTING.md)** — Contribution guidelines and development setup

---

**Status:** Experimental  
**Last Updated:** December 2026
