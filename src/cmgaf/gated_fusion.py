"""
src/cmgaf/gated_fusion.py
Cross-Modal Gated Attention Fusion (CMGAF) — Eqs. 12–18 in paper.

Eq. 12: Ã_i = A_i^agg W_a^T + b_a  ∈ R^{La × d}
Eq. 13: T̃_i = T_i W_t^T + b_t      ∈ R^{Lt × d}
Eq. 14: Q_a, K_t, V_t projections
Eq. 15: C_{a→t} = softmax(Q_a K_t^T / sqrt(dk)) V_t  ∈ R^{La × d}
         C_{t→a} = softmax(Q_t K_a^T / sqrt(dk)) V_a  ∈ R^{Lt × d}
Eq. 16: g_a = σ(w_g^T [ā_i; c_{a→t}] + b_g)
Eq. 17: g_t = σ(w_g^T [t̄_i; c_{t→a}] + b_g)
Eq. 18: f_i = g_a · c_{a→t} + g_t · c_{t→a} + (1-g_a)(1-g_t)·(ā_i + t̄_i)

Ablation variants (no_cmgaf): simple concatenation [ā_i; t̄_i] → MLP → f_i
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CMGAF(nn.Module):
    def __init__(
        self,
        acoustic_dim: int = 1024,
        textual_dim:  int = 768,
        shared_dim:   int = 512,
        num_heads:    int = 8,
        dropout:      float = 0.1,
    ):
        super().__init__()
        self.d        = shared_dim
        self.num_heads = num_heads
        self.dk       = shared_dim // num_heads

        # Projection layers (Eqs. 12–13)
        self.proj_a = nn.Linear(acoustic_dim, shared_dim)
        self.proj_t = nn.Linear(textual_dim,  shared_dim)

        # Cross-attention projections (Eq. 14)
        self.W_aQ = nn.Linear(shared_dim, shared_dim, bias=False)
        self.W_tK = nn.Linear(shared_dim, shared_dim, bias=False)
        self.W_tV = nn.Linear(shared_dim, shared_dim, bias=False)
        self.W_tQ = nn.Linear(shared_dim, shared_dim, bias=False)
        self.W_aK = nn.Linear(shared_dim, shared_dim, bias=False)
        self.W_aV = nn.Linear(shared_dim, shared_dim, bias=False)

        # Adaptive gating (Eqs. 16–17): input = [pooled_repr; pooled_cross]
        self.gate_a = nn.Linear(shared_dim * 2, 1)
        self.gate_t = nn.Linear(shared_dim * 2, 1)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(shared_dim)

    def _cross_attention(
        self,
        query: torch.Tensor,   # (B, Lq, d)
        key:   torch.Tensor,   # (B, Lk, d)
        value: torch.Tensor,   # (B, Lk, d)
    ) -> torch.Tensor:
        """Scaled dot-product cross-attention (Eq. 15)."""
        scores = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(self.dk)
        weights = F.softmax(scores, dim=-1)                # (B, Lq, Lk)
        weights = self.dropout(weights)
        return torch.bmm(weights, value)                   # (B, Lq, d)

    def forward(
        self,
        A_agg: torch.Tensor,   # (B, La, da) — WavLM frame sequence
        T:     torch.Tensor,   # (B, Lt, dt) — AraBERT token sequence
    ) -> torch.Tensor:
        """
        Returns:
            f_i: (B, d) — gated fused utterance representation
        """
        # Projection (Eqs. 12–13)
        A_tilde = self.proj_a(A_agg)   # (B, La, d)
        T_tilde = self.proj_t(T)       # (B, Lt, d)

        # Cross-attention (Eq. 14–15): acoustic queries attend over text
        Q_a = self.W_aQ(A_tilde)
        K_t = self.W_tK(T_tilde)
        V_t = self.W_tV(T_tilde)
        C_at = self._cross_attention(Q_a, K_t, V_t)  # (B, La, d)

        # Cross-attention (symmetric): text queries attend over acoustic
        Q_t = self.W_tQ(T_tilde)
        K_a = self.W_aK(A_tilde)
        V_a = self.W_aV(A_tilde)
        C_ta = self._cross_attention(Q_t, K_a, V_a)  # (B, Lt, d)

        # Mean-pool for utterance-level representations
        a_bar   = A_tilde.mean(dim=1)    # (B, d)
        t_bar   = T_tilde.mean(dim=1)    # (B, d)
        c_at_bar = C_at.mean(dim=1)      # (B, d)
        c_ta_bar = C_ta.mean(dim=1)      # (B, d)

        # Adaptive gating (Eqs. 16–17)
        g_a = torch.sigmoid(self.gate_a(torch.cat([a_bar, c_at_bar], dim=-1)))  # (B,1)
        g_t = torch.sigmoid(self.gate_t(torch.cat([t_bar, c_ta_bar], dim=-1)))  # (B,1)

        # Gated fusion (Eq. 18)
        f_i = (
            g_a * c_at_bar
            + g_t * c_ta_bar
            + (1 - g_a) * (1 - g_t) * (a_bar + t_bar)
        )                                # (B, d)

        return self.layer_norm(f_i)
