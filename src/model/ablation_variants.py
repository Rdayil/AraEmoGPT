"""
src/model/ablation_variants.py
Ablation model variants for Table IX.
Each variant disables one component of AraEmoGPT.
"""
import yaml
from src.model import AraEmoGPT

def build_variant(ablation_cfg: str, cfg: dict, num_classes: int, kb_index_path: str):
    """Returns the appropriate ablation model variant."""
    base_kwargs = dict(
        num_classes=num_classes,
        shared_dim=cfg["model"]["shared_dim"],
        lora_rank=cfg["lora"]["rank"],
        lora_alpha=cfg["lora"]["alpha"],
        top_p=cfg["raci"]["top_p"],
        top_r=cfg["raci"]["top_r"],
        dialect_bonus=cfg["raci"]["dialect_bonus"],
        kb_index_path=kb_index_path if ablation_cfg != "no_raci" else None,
    )
    model = AraEmoGPT(**base_kwargs)
    # Disable components per ablation config
    if ablation_cfg == "no_cmgaf":
        model.cmgaf.gating_disabled = True
    elif ablation_cfg == "no_hcet":
        model.bigru = None; model.transformer = None
    elif ablation_cfg == "no_llm":
        import torch.nn as nn
        model.llm_cls = nn.Linear(base_kwargs["shared_dim"], num_classes)
    elif ablation_cfg == "no_gating":
        model.cmgaf.gating_disabled = True
    elif ablation_cfg == "no_arabert":
        from transformers import AutoModel
        model.arabert_enc.bert = AutoModel.from_pretrained("bert-base-multilingual-cased")
    elif ablation_cfg in ("text_only", "audio_only"):
        model._modality = ablation_cfg
    return model
