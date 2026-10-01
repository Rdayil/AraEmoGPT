"""
src/encoders/wavlm_encoder.py
WavLM-Large acoustic encoder — Eqs. 9–10 in paper.

Eq. 9: A_i = WavLM(wav_i) ∈ R^{La × da}  (da = 1024)
Eq. 10: A_i^agg = sum_l w_l * A_i^l  (learnable per-layer weights, softmax-normalized)

Full frame sequence A_i^agg ∈ R^{La × da} is returned WITHOUT temporal pooling,
preserving acoustic frame resolution for cross-attention in CMGAF.
"""

import torch
import torch.nn as nn
from transformers import WavLMModel


class WavLMEncoder(nn.Module):
    def __init__(self, model_name: str = "microsoft/wavlm-large"):
        super().__init__()
        self.wavlm   = WavLMModel.from_pretrained(model_name, output_hidden_states=True)
        self.num_layers = self.wavlm.config.num_hidden_layers + 1  # 25 for WavLM-Large
        self.da         = self.wavlm.config.hidden_size             # 1024

        # Learnable layer weights (Eq. 10): w_l, softmax-normalized
        self.layer_weights = nn.Parameter(torch.ones(self.num_layers))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (B, T_samples) — raw audio, 16 kHz
        Returns:
            A_i_agg: (B, La, da) — weighted-aggregated frame sequence
        """
        outputs = self.wavlm(waveform, output_hidden_states=True)
        # hidden_states: tuple of (B, La, da) tensors, length = num_layers
        hidden_states = torch.stack(outputs.hidden_states, dim=1)  # (B, L, La, da)

        # Softmax-normalized layer weights (Eq. 10)
        weights = torch.softmax(self.layer_weights, dim=0)          # (L,)
        weights = weights.view(1, -1, 1, 1)                         # (1, L, 1, 1)

        # Weighted sum across layers
        A_agg = (weights * hidden_states).sum(dim=1)                # (B, La, da)
        return A_agg
