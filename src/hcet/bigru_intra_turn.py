"""
src/hcet/bigru_intra_turn.py
HCET intra-turn encoder — Eqs. 19–20 in paper.

Eq. 19: h_i→ = GRU→(f_i, h_{i-1}→),  h_i← = GRU←(f_i, h_{i+1}←)
Eq. 20: h_i^intra = [h_i→; h_i←]

BiGRU formulation follows Cho et al. [42].
"""

import torch
import torch.nn as nn


class BiGRUIntraTurn(nn.Module):
    def __init__(
        self,
        input_dim:  int = 512,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout:    float = 0.1,
    ):
        super().__init__()
        self.bigru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.output_dim = hidden_dim * 2   # bidirectional concat

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        """
        Args:
            f: (B, N, d) — sequence of fused utterance representations
               B=batch, N=utterances per conversation, d=shared_dim
        Returns:
            h_intra: (B, N, 2*hidden_dim) — bidirectional hidden states
        """
        h_intra, _ = self.bigru(f)   # (B, N, 2*hidden_dim)
        return h_intra
