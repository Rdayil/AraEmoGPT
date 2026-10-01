"""
src/encoders/arabert_encoder.py
AraBERT v2 textual encoder — Eq. 11 in paper.

Eq. 11: T_i = AraBERT(tokens_i) ∈ R^{Lt × dt}  (dt = 768)

Full token sequence T_i ∈ R^{Lt × dt} is returned WITHOUT [CLS] extraction,
preserving token-level resolution for cross-attention in CMGAF.
Using [CLS] alone would collapse the cross-attention softmax to a scalar
weight (value=1.0), eliminating frame-to-token alignment learning.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class AraBERTEncoder(nn.Module):
    def __init__(self, model_name: str = "aubmindlab/bert-large-arabertv02"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dt   = self.bert.config.hidden_size  # 768

    @staticmethod
    def get_tokenizer(model_name: str = "aubmindlab/bert-large-arabertv02"):
        return AutoTokenizer.from_pretrained(model_name)

    def forward(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids:      (B, Lt) — AraBERT subword token IDs
            attention_mask: (B, Lt) — 1 for real tokens, 0 for padding
        Returns:
            T_i: (B, Lt, dt) — full token sequence (no [CLS] extraction)
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state   # (B, Lt, dt=768)
