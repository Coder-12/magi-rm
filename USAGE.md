# Usage

Run all commands from the repository root.

## Install

```bash
pip install -r requirements.txt     # Python >= 3.10
pip install pytest matplotlib       # tests only
```

## Test (CPU, no downloads)

```bash
pytest tests/test_regressions.py
python tests/test_prm_orm_loss_smoke.py
python tests/test_prm_orm_loss_smoke_extended.py   # rewrites the PNGs in tests/
python scripts/check_orm_labels.py
```

## Train

Set `base_model` and `data.tokenizer_name` in `configs/rm_train_config.yaml` to a local OPT checkpoint, then:

```bash
python src/training/training_dual_rm.py configs/rm_train_config.yaml
```

A GPU is needed for a real run. Without one the script runs on CPU, which is practical only with a very small model.

Outputs go to `runs/`: `metrics.csv`, `metrics.jsonl` and `checkpoints/` (`best_model.pt`, `best_model_ema.pt`, `epoch_N.pt`).

## Load a checkpoint

```python
import torch
from src.models.dual_head_rm import DualHeadRM

model = DualHeadRM("path/to/opt-checkpoint", max_steps=15, pooling="last", freeze_base=True)
model.load_state_dict(torch.load("runs/checkpoints/best_model_ema.pt", map_location="cpu"))
model.eval()
# model(input_ids, attention_mask=mask) returns "orm_logits" (B,) and "prm_logits" (B, 15)
```

## Note

`src/train_reward_models.py` is an older second trainer. It expects per-question records with a `generated` list (see `configs/train_config.yaml`); those files are not in the repository.
