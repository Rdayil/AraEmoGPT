"""
training/train_ablation.py
Trains each ablation configuration for Table IX on IEMOCAP LOSO-CV.

Configs: full, no_cmgaf, no_raci, no_hcet, no_llm, no_gating,
         no_arabert, no_wavlm, text_only, audio_only

Usage:
    python training/train_ablation.py --config config/araemogpt_main.yaml
    python training/train_ablation.py --config config/araemogpt_main.yaml \
        --ablation_config no_raci
"""

import os
import argparse
import random
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.iemocap_dataset import IEMOCAPDataset
from src.utils.metrics        import compute_all_metrics


ABLATION_CONFIGS = [
    "full", "no_cmgaf", "no_raci", "no_hcet", "no_llm",
    "no_gating", "no_arabert", "no_wavlm", "text_only", "audio_only",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="config/araemogpt_main.yaml")
    p.add_argument(
        "--ablation_config",
        type=str,
        default=None,
        help="Run one specific ablation config. If None, runs all.",
        choices=ABLATION_CONFIGS + [None],
    )
    p.add_argument("--output_dir", type=str, default="checkpoints/ablation")
    p.add_argument("--kb_index",   type=str, default="knowledge_base/faiss_index")
    return p.parse_args()


def build_ablation_model(ablation_cfg: str, cfg: dict, num_classes: int,
                         kb_index_path: str):
    """
    Imports and instantiates the appropriate model variant.
    full → AraEmoGPT (src/model.py)
    others → ablation variants (src/model/ablation_variants.py)
    """
    if ablation_cfg == "full":
        from src.model import AraEmoGPT
        return AraEmoGPT(
            num_classes=num_classes,
            shared_dim=cfg["model"]["shared_dim"],
            lora_rank=cfg["lora"]["rank"],
            lora_alpha=cfg["lora"]["alpha"],
            top_p=cfg["raci"]["top_p"],
            top_r=cfg["raci"]["top_r"],
            dialect_bonus=cfg["raci"]["dialect_bonus"],
            kb_index_path=kb_index_path,
        )
    else:
        from src.model.ablation_variants import build_variant
        return build_variant(ablation_cfg, cfg, num_classes, kb_index_path)


def train_ablation(ablation_cfg: str, cfg: dict, device: torch.device,
                   output_dir: str, kb_index_path: str):
    num_classes = 4   # IEMOCAP 4-class
    bs          = cfg["training"]["batch_size"]
    epochs      = cfg["training"]["epochs"]

    print(f"\n{'='*55}")
    print(f"Ablation: {ablation_cfg}")
    print(f"{'='*55}")

    fold_wa = []
    for sess in [1, 2, 3, 4, 5]:
        train_ds = IEMOCAPDataset("data/raw/iemocap", test_session=sess,
                                  split="train", num_classes=num_classes)
        val_ds   = IEMOCAPDataset("data/raw/iemocap", test_session=sess,
                                  split="val",   num_classes=num_classes)
        train_ld = DataLoader(train_ds, bs, shuffle=True,  num_workers=4,
                              collate_fn=train_ds.collate_fn)
        val_ld   = DataLoader(val_ds,   bs, shuffle=False, num_workers=4,
                              collate_fn=val_ds.collate_fn)

        model = build_ablation_model(ablation_cfg, cfg, num_classes, kb_index_path)
        model.to(device)

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=cfg["training"]["learning_rate"],
        )
        best_val_wa = 0.0
        best_state  = None

        for epoch in range(1, epochs + 1):
            model.train()
            for batch in train_ld:
                logits = model(
                    batch["audio"].to(device),
                    batch["text_ids"].to(device),
                    batch["text_mask"].to(device),
                    batch["speaker_ids"].to(device),
                    batch["utt_indices"].to(device),
                )
                loss = torch.nn.functional.cross_entropy(
                    logits, batch["labels"].to(device)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            model.eval()
            preds, labs = [], []
            with torch.no_grad():
                for batch in val_ld:
                    logits = model(
                        batch["audio"].to(device),
                        batch["text_ids"].to(device),
                        batch["text_mask"].to(device),
                        batch["speaker_ids"].to(device),
                        batch["utt_indices"].to(device),
                    )
                    preds.extend(logits.argmax(-1).cpu().numpy().tolist())
                    labs.extend(batch["labels"].numpy().tolist())

            m = compute_all_metrics(np.array(labs), np.array(preds), num_classes)
            if m["WA (%)"] > best_val_wa:
                best_val_wa = m["WA (%)"]
                best_state  = {k: v.clone() for k, v in model.state_dict().items()}

        fold_wa.append(best_val_wa)
        del model

    mean_wa = float(np.mean(fold_wa))
    print(f"  LOSO-CV mean WA = {mean_wa:.2f}%  (folds: {fold_wa})")

    # Save checkpoint using best state from last fold (representative)
    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = os.path.join(output_dir, f"araemogpt_{ablation_cfg}.pt")
    torch.save({"model_state_dict": best_state, "mean_wa": mean_wa}, ckpt_path)
    print(f"  Saved: {ckpt_path}")
    return mean_wa


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    configs_to_run = (
        [args.ablation_config] if args.ablation_config else ABLATION_CONFIGS
    )

    results = {}
    for abl_cfg in configs_to_run:
        wa = train_ablation(abl_cfg, cfg, device, args.output_dir, args.kb_index)
        results[abl_cfg] = wa

    print("\n" + "="*55)
    print("Ablation Summary (Table IX reference)")
    print("="*55)
    for cfg_name, wa in results.items():
        print(f"  {cfg_name:<20}: WA={wa:.2f}%")


if __name__ == "__main__":
    main()
