"""
src/model.py
Full AraEmoGPT model assembly — Algorithm 1 (paper).

Connects: WavLMEncoder → AraBERTEncoder → CMGAF → RACI → HCET → LoRAClassifier
Training loop follows Algorithm 1 Steps 1–16.
Loss: L_total = L_CE + λ1·L_align + λ2·L_ret + λ3·L_reg  (Eqs. 5–8)
"""

import os
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from ..encoders.wavlm_encoder  import WavLMEncoder
from ..encoders.arabert_encoder import AraBERTEncoder
from ..cmgaf.gated_fusion       import CMGAF
from ..hcet.bigru_intra_turn    import BiGRUIntraTurn
from ..hcet.speaker_transformer_inter_turn import SpeakerAwareTransformer
from ..raci.retrieval_context_injection    import RACI
from ..llm_classifier.lora_adapter        import LoRAClassifier


class AraEmoGPT(nn.Module):
    def __init__(
        self,
        num_classes:  int = 4,
        shared_dim:   int = 512,
        lora_rank:    int = 16,
        lora_alpha:   int = 32,
        top_p:        int = 50,
        top_r:        int = 5,
        dialect_bonus:float = 0.15,
        kb_index_path:str = None,
    ):
        super().__init__()
        self.shared_dim = shared_dim

        # Module 1: Feature extraction
        self.wavlm_enc   = WavLMEncoder()
        self.arabert_enc = AraBERTEncoder()

        # Module 2: CMGAF fusion
        self.cmgaf = CMGAF(
            acoustic_dim=1024, textual_dim=768,
            shared_dim=shared_dim, num_heads=8,
        )

        # Module 3: HCET conversational tracker
        self.bigru       = BiGRUIntraTurn(input_dim=shared_dim, hidden_dim=256)
        self.transformer = SpeakerAwareTransformer(input_dim=512)

        # Module 4: RACI
        self.raci = RACI(
            shared_dim=shared_dim, kb_emb_dim=768,
            top_p=top_p, top_r=top_r, dialect_bonus=dialect_bonus,
        )

        # Module 5: LLM-guided classifier
        self.llm_cls = LoRAClassifier(
            shared_dim=shared_dim, num_classes=num_classes,
            lora_rank=lora_rank, lora_alpha=lora_alpha,
        )

        # Load KB if path provided
        if kb_index_path and os.path.exists(kb_index_path):
            self._load_kb(kb_index_path)

    def _load_kb(self, kb_index_path: str):
        import faiss
        index = faiss.read_index(os.path.join(kb_index_path, "araemogpt_kb.faiss"))
        embs  = np.load(os.path.join(kb_index_path, "kb_embeddings.npy"))
        import json
        with open(os.path.join(kb_index_path, "..", "kb_exemplars.jsonl")) as f:
            meta = [json.loads(l) for l in f]
        self.raci.load_kb(index, embs, meta)

    def forward(
        self,
        audio_feats:  torch.Tensor,    # (B, La, 1024) — WavLM features
        text_ids:     torch.Tensor,    # (B, Lt)
        text_mask:    torch.Tensor,    # (B, Lt)
        speaker_ids:  torch.Tensor,    # (B,) per-utterance speaker index
        utt_indices:  torch.Tensor,    # (B,) utterance position in conversation
        dialect_ids:  torch.Tensor = None,
        raw_waveform: torch.Tensor = None,   # (B, T) — if re-encoding from scratch
    ) -> torch.Tensor:
        """
        Returns logits: (B, num_classes)
        """
        # Feature extraction (Eqs. 9–11)
        if raw_waveform is not None:
            A_agg = self.wavlm_enc(raw_waveform)
        else:
            A_agg = audio_feats          # pre-extracted

        T = self.arabert_enc(text_ids, text_mask)

        # CMGAF fusion (Eqs. 12–18)
        f_i = self.cmgaf(A_agg, T)      # (B, shared_dim)

        # HCET (Eqs. 19–21)
        # Treat each utterance independently in batch; full conv. tracking
        # in training/train.py (full conversation batching)
        f_seq   = f_i.unsqueeze(1)                  # (B, 1, d) — single-turn batch
        h_intra = self.bigru(f_seq)                 # (B, 1, 512)
        spk_seq = speaker_ids.unsqueeze(1)          # (B, 1)
        h_inter = self.transformer(h_intra, spk_seq).squeeze(1)  # (B, 512)

        # Placeholder r_i (zero if KB not loaded)
        z_i     = h_inter
        if self.raci.faiss_index is not None:
            z_aug = self.raci(f_i, z_i, dialect_ids)
        else:
            z_aug = z_i

        # LLM-guided classification (Eqs. 22–23)
        logits = self.llm_cls(z_aug, f_i)
        return logits

    @classmethod
    def from_pretrained(
        cls,
        config_path:     str,
        checkpoint_path: str,
        num_classes:     int,
        kb_index_path:   str = None,
    ) -> "AraEmoGPT":
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        model = cls(
            num_classes=num_classes,
            shared_dim=cfg["model"]["shared_dim"],
            lora_rank=cfg["lora"]["rank"],
            lora_alpha=cfg["lora"]["alpha"],
            top_p=cfg["raci"]["top_p"],
            top_r=cfg["raci"]["top_r"],
            dialect_bonus=cfg["raci"]["dialect_bonus"],
            kb_index_path=kb_index_path,
        )
        state = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state["model_state_dict"], strict=False)
        return model

    def compute_loss(
        self,
        logits:  torch.Tensor,   # (B, C)
        labels:  torch.Tensor,   # (B,)
        A_agg:   torch.Tensor,   # (B, La, da) — for alignment loss
        T:       torch.Tensor,   # (B, Lt, dt)
        r_i:     torch.Tensor,   # (B, d)
        z_i:     torch.Tensor,   # (B, d)
        lambda1: float = 0.3,
        lambda2: float = 0.2,
        lambda3: float = 0.01,
        tau:     float = 0.07,
    ) -> torch.Tensor:
        """
        L_total = L_CE + λ1·L_align + λ2·L_ret + λ3·L_reg  (Eq. 5)
        """
        # L_CE (Eq. 6)
        L_ce = F.cross_entropy(logits, labels)

        # L_align (Eq. 7): cosine similarity between acoustic and textual mean reps
        a_mean = A_agg.mean(dim=1)     # (B, da)
        t_mean = T.mean(dim=1)         # (B, dt)
        a_norm = F.normalize(self.cmgaf.proj_a(a_mean), dim=-1)
        t_norm = F.normalize(self.cmgaf.proj_t(t_mean), dim=-1)
        L_align = (1 - (a_norm * t_norm).sum(dim=-1)).mean()

        # L_ret (Eq. 8): contrastive retrieval relevance
        sims = torch.matmul(r_i, z_i.T) / tau   # (B, B)
        pos_labels = torch.arange(sims.size(0), device=sims.device)
        L_ret = F.cross_entropy(sims, pos_labels)

        # L_reg: L2 regularization
        L_reg = sum(p.pow(2).sum() for p in self.parameters() if p.requires_grad)

        return L_ce + lambda1 * L_align + lambda2 * L_ret + lambda3 * L_reg
