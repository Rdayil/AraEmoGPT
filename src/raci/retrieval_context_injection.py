"""
src/raci/retrieval_context_injection.py
Retrieval-Augmented Context Injection (RACI) — Eqs. 24–28 in paper.

Eq. 24: k_j = ArabicSentEnc(exemplar_j) ∈ R^dk
Eq. 25: P_i = TopP(sim(f_i, k_j))   — FAISS ANN Stage 1
Eq. 26: score_j = f_i^T W_rank k_j + β · dialect_match(u_i, k_j)  — Stage 2
Eq. 27: r_i = sum_{j∈R_i} α_j · k_j  (attention-weighted aggregation)
Eq. 28: z_i^aug = LayerNorm(z_i + γ · MLP_inject(r_i))

Algorithm 2 (paper): Steps 1–7 are implemented in forward().

dialect_match(u_i, k_j) is a binary indicator: 1 if predicted dialect of u_i
matches dialect label of k_j, 0 otherwise. For non-Arabic datasets
(IEMOCAP, MELD) β is set to 0, disabling the dialect bonus.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class RACI(nn.Module):
    def __init__(
        self,
        shared_dim:   int = 512,
        kb_emb_dim:   int = 768,
        top_p:        int = 50,
        top_r:        int = 5,
        dialect_bonus:float = 0.15,
        mlp_layers:   int = 2,
        mlp_hidden:   int = 512,
        faiss_index=None,
        kb_embeddings: np.ndarray = None,
        kb_metadata:   list = None,
    ):
        super().__init__()
        self.top_p         = top_p
        self.top_r         = top_r
        self.dialect_bonus = dialect_bonus

        # Query projection (Algorithm 2 Step 1): f_i → q_i
        self.query_proj = nn.Linear(shared_dim, kb_emb_dim)

        # Learnable reranker projection W_rank (Eq. 26)
        self.W_rank = nn.Linear(kb_emb_dim, kb_emb_dim, bias=False)

        # Context injection MLP (Eq. 28)
        layers = []
        in_dim = kb_emb_dim
        for _ in range(mlp_layers - 1):
            layers += [nn.Linear(in_dim, mlp_hidden), nn.ReLU()]
            in_dim = mlp_hidden
        layers.append(nn.Linear(in_dim, shared_dim))
        self.mlp_inject = nn.Sequential(*layers)

        # Learnable injection scale γ (Eq. 28), initialized to 1.0
        self.gamma = nn.Parameter(torch.ones(1))

        self.layer_norm = nn.LayerNorm(shared_dim)

        # FAISS index and KB metadata (loaded separately via load_kb)
        self.faiss_index   = faiss_index
        self.kb_embeddings = kb_embeddings   # (|K|, kb_emb_dim) numpy array
        self.kb_metadata   = kb_metadata     # list of dicts with 'dialect', 'emotion'

    def load_kb(self, faiss_index, kb_embeddings: np.ndarray, kb_metadata: list):
        self.faiss_index   = faiss_index
        self.kb_embeddings = kb_embeddings
        self.kb_metadata   = kb_metadata

    def set_top_r(self, top_r: int):
        """Allows Top-R sensitivity sweep (eval_topR_sensitivity.py)."""
        self.top_r = top_r

    def forward(
        self,
        f_i:          torch.Tensor,    # (B, shared_dim) — CMGAF output
        z_i:          torch.Tensor,    # (B, shared_dim) — pre-LLM representation
        dialect_ids:  torch.Tensor = None,  # (B,) predicted dialect index; None → β=0
    ) -> torch.Tensor:
        """
        Implements Algorithm 2 Steps 1–7.
        Returns:
            z_i_aug: (B, shared_dim) — context-injected representation (Eq. 28)
        """
        B = f_i.size(0)

        # Step 1: project f_i to query space
        q_i = self.query_proj(f_i)                         # (B, kb_emb_dim)
        q_np = q_i.detach().cpu().float().numpy()

        r_i_list = []
        for b in range(B):
            # Step 2: FAISS ANN search — Top-P candidates (Eq. 25)
            if self.faiss_index is not None:
                _, I = self.faiss_index.search(q_np[b:b+1], self.top_p)
                cand_idx = I[0].tolist()
            else:
                # Fallback: exact cosine search (no FAISS — for CPU testing)
                kb_t = torch.tensor(self.kb_embeddings, dtype=torch.float32)
                sims = F.cosine_similarity(
                    q_i[b].unsqueeze(0), kb_t, dim=-1
                )
                cand_idx = sims.topk(self.top_p).indices.tolist()

            # Step 3: reranking (Eq. 26)
            cand_embs = torch.tensor(
                self.kb_embeddings[cand_idx], dtype=torch.float32,
                device=f_i.device
            )                                               # (P, kb_emb_dim)
            scores = (self.W_rank(cand_embs) * q_i[b]).sum(-1)  # (P,)

            # Dialect bonus (binary indicator, Eq. 26)
            if dialect_ids is not None and self.kb_metadata is not None:
                pred_dialect = int(dialect_ids[b].item())
                for ci, idx in enumerate(cand_idx):
                    kb_dialect = self.kb_metadata[idx].get("dialect_id", -1)
                    if kb_dialect == pred_dialect:
                        scores[ci] += self.dialect_bonus

            top_r_idx = scores.topk(min(self.top_r, len(cand_idx))).indices

            # Step 4–5: attention-weighted aggregation (Eq. 27)
            top_embs = cand_embs[top_r_idx]                # (R, kb_emb_dim)
            alpha    = F.softmax(scores[top_r_idx], dim=0) # (R,)
            r_i      = (alpha.unsqueeze(-1) * top_embs).sum(0)  # (kb_emb_dim,)
            r_i_list.append(r_i)

        r_i_batch = torch.stack(r_i_list, dim=0)           # (B, kb_emb_dim)

        # Step 6: context injection (Eq. 28)
        z_aug = self.layer_norm(z_i + self.gamma * self.mlp_inject(r_i_batch))

        return z_aug
