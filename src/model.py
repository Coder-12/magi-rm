# src/model.py
"""
RewardModel wrapper.

- Uses a causal LM backbone (AutoModelForCausalLM) as encoder.
- Pools the hidden state of the last attended token.
- Two heads:
    - orm_head: linear -> scalar logits (BCEWithLogitsLoss)
    - prm_head: linear -> scalar regression (MSELoss)
"""

from typing import Optional
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoConfig, PreTrainedModel, PreTrainedTokenizerBase


class RewardModel(nn.Module):
    def __init__(self, backbone_name: str, device: Optional[torch.device] = None):
        super().__init__()
        # Load backbone
        self.backbone_name = backbone_name
        self.backbone = AutoModelForCausalLM.from_pretrained(backbone_name, output_hidden_states=True)
        hidden_size = self.backbone.config.hidden_size

        # Two separate heads
        self.orm_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 1)  # returns logits
        )

        self.prm_head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 1),  # regression scalar in [0..1] (we'll not enforce activation here)
            # Note: training uses MSE against normalized target
        )

        if device is not None:
            self.to(device)

    def _get_pooled_representation(self, input_ids, attention_mask, tokenizer):
        """
        Get a pooled hidden vector per sample.
        Uses the last attended token. `tokenizer` is kept for call compatibility.
        """
        # forward through backbone to get hidden states
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        # last_hidden_state shape: (batch, seq_len, hidden)
        last_hidden = outputs.hidden_states[-1]  # already the final layer
        # Last attended token, for left or right padding. Do not search for the EOS id:
        # for OPT it is also BOS, so the match can be the first token for every input.
        reversed_mask = attention_mask.long().flip(dims=[1])
        idx = attention_mask.size(1) - 1 - reversed_mask.argmax(dim=1)
        rows = torch.arange(last_hidden.size(0), device=last_hidden.device)
        return last_hidden[rows, idx.to(last_hidden.device)]

    def forward(self, input_ids, attention_mask, tokenizer: Optional[PreTrainedTokenizerBase] = None):
        """
        Returns dict: {'orm_logits': (B,1), 'prm_pred': (B,1)}
        """
        # Get pooled hidden representation
        pooled = self._get_pooled_representation(input_ids, attention_mask, tokenizer)
        orm_logits = self.orm_head(pooled).squeeze(-1)
        prm_pred = self.prm_head(pooled).squeeze(-1)
        return {"orm_logits": orm_logits, "prm_pred": prm_pred}
