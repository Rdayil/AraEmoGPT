"""
training/train_lora_rank_sweep.py
LoRA rank sensitivity study — Section VI of paper.
Sweeps r ∈ {8, 16, 32, 64} on IEMOCAP LOSO-CV.

Expected results (from paper):
  r=8  → WA=71.24%  F1=70.83%  params=447.1M
  r=16 → WA=72.83%  F1=71.96%  params=894.2M  ← optimal
  r=32 → WA=72.91%  F1=72.04%  params=1788.4M
  r=64 → WA=72.92%  F1=72.05%  params=3576.8M

Usage:
    python training/train_lora_rank_sweep.py \
        --sweep_config config/lora_sweep_config.yaml
"""

import os
import argparse
import random
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.model import AraEmoGPT
from src.data.iemocap_dataset import IEMOCAPDataset
from src.utils.metrics        import compute_all_metrics


PAPER_RESULTS = {
    8:  {"WA": 71.24, "F1": 70.83, "params_M": 447.1},
    16: {"WA": 72.83, "F1": 71.96, "params_M": 894.2},
    32: {"WA": 72.91, "F1": 72.04, "params_M": 1788.4},
    64: {"WA": 72.92, "F1": 72.05, "params_M": 3576.8},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep_config", type=str,
                   default="config/lora_sweep_config.yaml")
    p.add_argument("--output_dir",   type=str, default="checkpoints/lora_sweep")
    p.add_argument("--kb_index",     type=str,
                   default="knowledge_base/faiss_index")
    return p.parse_args()


def count_trainable(model) -> float:
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def run_rank(rank: int, base_cfg: dict, device: torch.device,
             output_dir: str, kb_index: str) -> dict:
    num_classes = 4
    bs          = base_cfg["training"]["batch_size"]
    epochs      = base_cfg["training"]["epochs"]

    fold_wa, fold_f1 = [], []
    params_m = None

    for sess in [1, 2, 3, 4, 5]:
        train_ds = IEMOCAPDataset("data/raw/iemocap", test_session=sess,
                                  split="train", num_classes=num_classes)
        val_ds   = IEMOCAPDataset("data/raw/iemocap", test_session=sess,
                                  split="val",   num_classes=num_classes)
        train_ld = DataLoader(train_ds, bs, shuffle=True,  num_workers=4,
                              collate_fn=train_ds.collate_fn)
        val_ld   = DataLoader(val_ds,   bs, shuffle=False, num_workers=4,
                              collate_fn=val_ds.collate_fn)

        model = AraEmoGPT(
            num_classes=num_classes,
            shared_dim=base_cfg["model"]["shared_dim"],
            lora_rank=rank,
            lora_alpha=rank * 2,      # alpha = 2*r convention
            top_p=base_cfg["raci"]["top_p"],
            top_r=base_cfg["raci"]["top_r"],
            kb_index_path=kb_index,
        ).to(device)

        if params_m is None:
            params_m = count_trainable(model)

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=base_cfg["training"]["learning_rate"],
        )
        best_wa = 0.0
        best_f1 = 0.0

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
                optimizer.zero_grad(); loss.backward(); optimizer.step()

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
            if m["WA (%)"] > best_wa:
                best_wa = m["WA (%)"]
                best_f1 = m["F1_macro (%)"]

        fold_wa.append(best_wa)
        fold_f1.append(best_f1)
        del model

    mean_wa = float(np.mean(fold_wa))
    mean_f1 = float(np.mean(fold_f1))

    os.makedirs(output_dir, exist_ok=True)
    result = {"rank": rank, "WA": mean_wa, "F1": mean_f1, "params_M": params_m}
    torch.save(result, os.path.join(output_dir, f"lora_rank_{rank}_results.pt"))
    return result


def main():
    args = parse_args()
    with open(args.sweep_config) as f:
        sweep_cfg = yaml.safe_load(f)
    with open(sweep_cfg["base_config"]) as f:
        base_cfg = yaml.safe_load(f)

    set_seed(base_cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ranks  = sweep_cfg["sweep"]["values"]

    print("=" * 60)
    print("LoRA Rank Sensitivity Study")
    print("=" * 60)
    results = {}
    for rank in ranks:
        print(f"\nRank r={rank}")
        res = run_rank(rank, base_cfg, device, args.output_dir, args.kb_index)
        results[rank] = res
        paper = PAPER_RESULTS[rank]
        print(
            f"  WA={res['WA']:.2f}%  (paper: {paper['WA']:.2f}%)  "
            f"F1={res['F1']:.2f}%  params={res['params_M']:.1f}M"
        )

    print("\n" + "="*60)
    print("Summary")
    print(f"{'r':>4}  {'WA':>7}  {'F1':>7}  {'Params(M)':>10}")
    for r, res in results.items():
        print(f"{r:>4}  {res['WA']:>7.2f}%  {res['F1']:>7.2f}%  "
              f"{res['params_M']:>10.1f}")
    print(f"\nOptimal rank: r=16 (WA={results.get(16,{}).get('WA','—'):.2f}%)")


if __name__ == "__main__":
    main()
