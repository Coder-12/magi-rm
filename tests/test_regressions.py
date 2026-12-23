"""Offline regression tests: tiny random-weight OPT, invented token ids, no downloads.

Run: pytest tests/test_regressions.py
"""
import json
import os
import sys

import pytest
import torch
import torch.nn as nn
from transformers import OPTConfig, OPTModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.losses.prm_orm_losses import combined_prm_orm_loss
from src.model import RewardModel
from src.models.dual_head_rm import DualHeadRM
from src.training.evaluation import evaluate_rm

T, BOS, PAD = 64, 2, 1
LENGTHS = (12, 30, 47)


def tiny_opt():
    torch.manual_seed(0)
    cfg = OPTConfig(vocab_size=200, hidden_size=32, word_embed_proj_dim=32, num_hidden_layers=2,
                    num_attention_heads=4, ffn_dim=64, max_position_embeddings=T, dropout=0.0,
                    attention_dropout=0.0)
    return OPTModel(cfg).eval()


def batch(side):
    """BOS-prefixed rows of different content and length, like the OPT tokenizer output."""
    gen = torch.Generator().manual_seed(1)
    rows = [[BOS] + torch.randint(5, 200, (n - 1,), generator=gen).tolist() for n in LENGTHS]
    ids = torch.full((len(rows), T), PAD)
    mask = torch.zeros(len(rows), T, dtype=torch.long)
    for i, row in enumerate(rows):
        where = slice(0, len(row)) if side == "right" else slice(T - len(row), T)
        ids[i, where] = torch.tensor(row)
        mask[i, where] = 1
    return rows, ids, mask


def dual_head(pooling):
    model = DualHeadRM.__new__(DualHeadRM)  # skip the checkpoint loading in __init__
    nn.Module.__init__(model)
    model.base, model.pooling, model.max_steps = tiny_opt(), pooling, 4
    model.drop = nn.Dropout(0.0)
    model.orm_proj, model.prm_mlp = nn.Linear(32, 1), nn.Linear(32, 4)
    return model.eval()


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("pooling", ["last", "eos"])
def test_dual_head_scores_depend_on_the_input(side, pooling):
    model = dual_head(pooling)
    rows, ids, mask = batch(side)
    with torch.no_grad():
        out = model(ids, attention_mask=mask)
        pooled = out["pooled_repr"]
        assert (pooled[0] - pooled[1]).abs().max() > 1e-3
        assert (pooled[1] - pooled[2]).abs().max() > 1e-3
        for i, row in enumerate(rows):  # equals the last state of the row scored alone
            alone = model.base(torch.tensor([row])).last_hidden_state[0, -1]
            assert torch.allclose(pooled[i], alone, atol=1e-5)


@pytest.mark.parametrize("side", ["left", "right"])
def test_second_trainer_model_pools_the_last_token(side):
    model = RewardModel.__new__(RewardModel)
    nn.Module.__init__(model)
    base = tiny_opt()

    class Backbone(nn.Module):
        def forward(self, input_ids, attention_mask, return_dict=True):
            out = base(input_ids, attention_mask=attention_mask)
            out.hidden_states = (out.last_hidden_state,)
            return out

    model.backbone = Backbone()
    tokenizer = type("Tok", (), {"eos_token_id": BOS})()
    rows, ids, mask = batch(side)
    with torch.no_grad():
        pooled = model._get_pooled_representation(ids, mask, tokenizer)
        for i, row in enumerate(rows):
            alone = base(torch.tensor([row])).last_hidden_state[0, -1]
            assert torch.allclose(pooled[i], alone, atol=1e-5)


def loss_inputs():
    """Row 0 has step labels. Row 1 is ORM-only (empty step mask)."""
    steps = torch.tensor([[0.4, -0.2, 0.9], [0.0, 0.0, 0.0]])
    targets = torch.tensor([[1.0, 0.5, 0.8], [0.0, 0.0, 0.0]])
    mask = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    return dict(orm_logits=torch.tensor([0.3, 1.2]), orm_targets=torch.tensor([1.0, 1.0]),
                step_preds=steps, step_targets=targets, step_mask=mask)


@pytest.mark.parametrize("confidence", [None, torch.tensor([1.0, 1.0])])
def test_orm_only_rows_do_not_change_prm_losses(confidence):
    both = loss_inputs()
    first = {k: v[:1] for k, v in both.items()}
    conf = {} if confidence is None else {"chain_confidence": confidence}
    conf_first = {k: v[:1] for k, v in conf.items()}
    mixed = combined_prm_orm_loss(**both, **conf)[1]
    alone = combined_prm_orm_loss(**first, **conf_first)[1]
    for key in ("prm_step_loss", "prm_mean_loss", "prm_prod_loss", "consistency_loss",
                "prm_mean_pred_mean", "prm_prod_pred_mean"):
        assert torch.allclose(mixed[key], alone[key]), key


def test_consistency_term_does_not_push_orm_only_rows_down():
    inputs = loss_inputs()
    inputs["orm_logits"] = inputs["orm_logits"].clone().requires_grad_(True)
    combined_prm_orm_loss(**inputs, lambda_orm=0.0)[0].backward()
    assert inputs["orm_logits"].grad[1] == 0


def test_evaluation_prm_metrics_ignore_orm_only_rows():
    values = loss_inputs()

    class Fixed(nn.Module):
        def __init__(self, orm, steps):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))
            self.orm, self.steps = orm, steps

        def forward(self, input_ids, **kwargs):
            return {"orm_logits": self.orm, "prm_logits": self.steps}

    def run(n):
        data = {"input_ids": torch.ones(n, 2, dtype=torch.long),
                "attention_mask": torch.ones(n, 2, dtype=torch.long),
                "step_targets": values["step_targets"][:n].clone(),
                "step_mask": values["step_mask"][:n].clone(),
                "orm_label": values["orm_targets"][:n].long()}
        model = Fixed(values["orm_logits"][:n], values["step_preds"][:n])
        return evaluate_rm(model, [data], {}, device=torch.device("cpu"))

    mixed, alone = run(2), run(1)
    for key in ("val_prm_step_mse", "val_prm_step_mae", "val_consistency_mse",
                "val_prm_mean_pred_mean", "val_prm_prod_pred_mean"):
        assert mixed[key] == pytest.approx(alone[key]), key


def test_backward_works_with_half_precision_model_outputs():
    inputs = loss_inputs()
    inputs["orm_logits"] = inputs["orm_logits"].half().requires_grad_(True)
    inputs["step_preds"] = inputs["step_preds"].half().requires_grad_(True)
    total, _ = combined_prm_orm_loss(**inputs)
    total.backward()
    assert torch.isfinite(inputs["orm_logits"].grad).all()
    assert torch.isfinite(inputs["step_preds"].grad).all()


@pytest.mark.parametrize("side", ["left", "right"])
def test_long_inputs_keep_bos_and_the_end(tmp_path, monkeypatch, side):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    from src.data import dataloader_rm

    vocab = {"<unk>": 0, "<pad>": PAD, "</s>": BOS}
    vocab.update({f"w{i}": i + 3 for i in range(40)})
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.post_processor = processors.TemplateProcessing(single="</s> $A", special_tokens=[("</s>", BOS)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="</s>", eos_token="</s>",
                                        pad_token="<pad>", unk_token="<unk>", padding_side=side)
    monkeypatch.setattr(dataloader_rm.AutoTokenizer, "from_pretrained", lambda *a, **k: tokenizer)

    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"prompt": " ".join(f"w{i}" for i in range(30)), "label": 1}) + "\n")
    item = dataloader_rm.RewardDataset(str(path), "unused", max_length=8, max_steps=4)[0]
    assert item["input_ids"].tolist() == [BOS] + [i + 3 for i in range(23, 30)]
    assert item["orm_label"].item() == 1
