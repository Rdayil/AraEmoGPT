"""
src/llm_classifier/lora_adapter.py
LoRA-adapted AceGPT-7B LLM classifier — Eqs. 22–23 in paper.

Eq. 22: z_i = MLP(h_i^inter || r_i)
Eq. 23: ŷ_i = softmax(W_c · LLM_LoRA(z_i) + b_c)

LoRA configuration (Table V): rank r=16, alpha=32.
Trainable parameters: 894.2M (87.5% reduction vs full Emotion-LLaMA).
Target modules: q_proj, v_proj (attention layers of AceGPT-7B).
LoRA adaptation follows Ding et al. [34].
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType


class LoRAClassifier(nn.Module):
    def __init__(
        self,
        llm_name:       str = "FreedomIntelligence/AceGPT-7B",
        lora_rank:      int = 16,
        lora_alpha:     int = 32,
        lora_dropout:   float = 0.05,
        shared_dim:     int = 512,
        kb_emb_dim:     int = 768,
        num_classes:    int = 4,
        llm_hidden_dim: int = 4096,   # AceGPT-7B hidden size
    ):
        super().__init__()

        # MLP projection (Eq. 22): [h_inter || r_i] → z_i
        # Input: HCET output (shared_dim) concatenated with RACI context (shared_dim)
        self.mlp_proj = nn.Sequential(
            nn.Linear(shared_dim + shared_dim, llm_hidden_dim),
            nn.GELU(),
            nn.Linear(llm_hidden_dim, llm_hidden_dim),
        )

        # LoRA-adapted AceGPT-7B
        base_model = AutoModelForCausalLM.from_pretrained(
            llm_name,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "v_proj"],
        )
        self.llm = get_peft_model(base_model, lora_cfg)

        # Classification head (Eq. 23): LLM last hidden → logits
        self.classifier = nn.Linear(llm_hidden_dim, num_classes)

    def forward(self, h_inter: torch.Tensor, r_i: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h_inter: (B, shared_dim) — HCET inter-turn output
            r_i:     (B, shared_dim) — RACI context vector
        Returns:
            logits: (B, num_classes)
        """
        # Eq. 22
        z_i = self.mlp_proj(torch.cat([h_inter, r_i], dim=-1))   # (B, llm_hidden)
        z_i = z_i.unsqueeze(1)                                    # (B, 1, llm_hidden)

        # LLM forward: pass z_i as inputs_embeds (single-token)
        llm_out = self.llm(inputs_embeds=z_i, output_hidden_states=True)
        last_hidden = llm_out.hidden_states[-1][:, 0, :]          # (B, llm_hidden)

        # Eq. 23
        logits = self.classifier(last_hidden)                     # (B, num_classes)
        return logits
