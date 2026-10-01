"""
src/hcet/speaker_transformer_inter_turn.py
HCET inter-turn speaker-aware Transformer — Eq. 21 in paper.

Eq. 21: h_i^inter = TransformerEnc(h_i^intra + p_i^spk + p_i^pos)

p_i^spk: learnable speaker embedding
p_i^pos: sinusoidal positional encoding
Transformer encoder follows Vaswani et al. [41].
"""

import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, :x.size(1), :]


class SpeakerAwareTransformer(nn.Module):
    def __init__(
        self,
        input_dim:    int = 512,   # = 2 * bigru_hidden
        num_heads:    int = 8,
        num_layers:   int = 2,
        ff_dim:       int = 1024,
        dropout:      float = 0.1,
        max_speakers: int = 10,
        max_turns:    int = 200,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, input_dim)

        # Learnable speaker embedding (p_i^spk)
        self.speaker_emb = nn.Embedding(max_speakers, input_dim)

        # Sinusoidal positional encoding (p_i^pos)
        self.pos_enc = SinusoidalPositionalEncoding(input_dim, max_turns)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_dim = input_dim

    def forward(
        self,
        h_intra:     torch.Tensor,   # (B, N, input_dim)
        speaker_ids: torch.Tensor,   # (B, N) integer speaker indices
        padding_mask:torch.Tensor = None,  # (B, N) True where padded
    ) -> torch.Tensor:
        """
        Returns:
            h_inter: (B, N, input_dim)
        """
        p_spk = self.speaker_emb(speaker_ids)          # (B, N, d)
        p_pos = self.pos_enc(h_intra)                  # (1, N, d)
        x = h_intra + p_spk + p_pos                    # Eq. 21 input
        h_inter = self.transformer(x, src_key_padding_mask=padding_mask)
        return h_inter
