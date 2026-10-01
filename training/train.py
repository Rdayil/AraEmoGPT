"""
training/train.py
Full AraEmoGPT training — Algorithm 1 (paper).
Supports IEMOCAP (LOSO-CV), MELD (fixed split), ArPanEmo (70/15/15).

Usage:
    python training/train.py --config config/araemogpt_main.yaml --dataset iemocap
    python training/train.py --config config/araemogpt_main.yaml --dataset meld
    python training/train.py --config config/araemogpt_main.yaml --dataset arpanemo
"""

import os
import argparse
import random
import yaml
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.model import AraEmoGPT
from src.data.iemocap_dataset  import IEMOCAPDataset
from src.data.meld_dataset      import MELDDataset
from src.data.arpanemo_dataset  import ArPanEmoDataset
from src.utils.metrics          import compute_all_metrics


DATASET_NUM_CLASSES = {"iemocap": 4, "meld": 7, "arpanemo": 10}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",   type=str, required=True)
    p.add_argument("--dataset",  type=str, required=True,
                   choices=["iemocap", "meld", "arpanemo"])
    p.add_argument("--kb_index", type=str, default="knowledge_base/faiss_index")
    p.add_argument("--output_dir", type=str, default="checkpoints")
    p.add_argument("--iemocap_test_session", type=int, default=None,
                   help="For IEMOCAP LOSO-CV: which session to hold out (1-5). "
                        "If None, runs all 5 folds.")
    return p.parse_args()


def get_loaders(dataset: str, cfg: dict, args) -> tuple:
    bs = cfg["training"]["batch_size"]
    if dataset == "iemocap":
        sessions = (
            [args.iemocap_test_session]
            if args.iemocap_test_session
            else [1, 2, 3, 4, 5]
        )
        return sessions, cfg
    elif dataset == "meld":
        train_ds = MELDDataset("data/raw/meld", split="train", num_classes=7)
        val_ds   = MELDDataset("data/raw/meld", split="val",   num_classes=7)
        train_ld = DataLoader(train_ds, bs, shuffle=True,  num_workers=4,
                              collate_fn=train_ds.collate_fn)
        val_ld   = DataLoader(val_ds,   bs, shuffle=False, num_workers=4,
                              collate_fn=val_ds.collate_fn)
        return [(train_ld, val_ld)], cfg
    else:  # arpanemo
        train_ds = ArPanEmoDataset("data/raw/arpanemo", split="train",
                                   num_classes=10, tts_audio=True)
        val_ds   = ArPanEmoDataset("data/raw/arpanemo", split="val",
                                   num_classes=10, tts_audio=True)
        train_ld = DataLoader(train_ds, bs, shuffle=True,  num_workers=4,
                              collate_fn=train_ds.collate_fn)
        val_ld   = DataLoader(val_ds,   bs, shuffle=False, num_workers=4,
                              collate_fn=val_ds.collate_fn)
        return [(train_ld, val_ld)], cfg


def train_one_fold(
    model:       AraEmoGPT,
    train_loader:DataLoader,
    val_loader:  DataLoader,
    cfg:         dict,
    device:      torch.device,
    save_path:   str,
    num_classes: int,
) -> None:
    epochs       = cfg["training"]["epochs"]
    lr           = cfg["training"]["learning_rate"]
    warmup_steps = cfg["training"]["warmup_steps"]
    lambda1      = cfg["loss"]["lambda1"]
    lambda2      = cfg["loss"]["lambda2"]
    lambda3      = cfg["loss"]["lambda3"]

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        betas=(cfg["training"]["beta1"], cfg["training"]["beta2"]),
        weight_decay=cfg["training"]["weight_decay"],
    )

    total_steps = epochs * len(train_loader)
    scheduler   = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    best_wa = 0.0
    step    = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            # Linear warmup
            if step < warmup_steps:
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * step / warmup_steps

            audio   = batch["audio"].to(device)
            tids    = batch["text_ids"].to(device)
            tmask   = batch["text_mask"].to(device)
            spk     = batch["speaker_ids"].to(device)
            utt_idx = batch["utt_indices"].to(device)
            labels  = batch["labels"].to(device)

            logits = model(audio, tids, tmask, spk, utt_idx)
            loss   = model.compute_loss(
                logits, labels,
                audio, model.arabert_enc(tids, tmask),
                torch.zeros(audio.size(0), model.shared_dim, device=device),
                torch.zeros(audio.size(0), model.shared_dim, device=device),
                lambda1, lambda2, lambda3,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step >= warmup_steps:
                scheduler.step()
            step += 1
            total_loss += loss.item()

        # Validation
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(
                    batch["audio"].to(device),
                    batch["text_ids"].to(device),
                    batch["text_mask"].to(device),
                    batch["speaker_ids"].to(device),
                    batch["utt_indices"].to(device),
                )
                all_preds.extend(logits.argmax(-1).cpu().numpy().tolist())
                all_labels.extend(batch["labels"].numpy().tolist())

        metrics = compute_all_metrics(
            np.array(all_labels), np.array(all_preds), num_classes
        )
        wa = metrics["WA (%)"]
        print(
            f"  Epoch {epoch:2d}  loss={total_loss/len(train_loader):.4f}"
            f"  val WA={wa:.2f}%  UAR={metrics['UAR (%)']:.2f}%"
        )

        if wa > best_wa:
            best_wa = wa
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(),
                 "val_metrics": metrics},
                save_path,
            )
            print(f"    ✓ New best WA={wa:.2f}% — checkpoint saved.")


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["training"]["seed"])
    device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = DATASET_NUM_CLASSES[args.dataset]

    os.makedirs(args.output_dir, exist_ok=True)

    if args.dataset == "iemocap":
        sessions = (
            [args.iemocap_test_session] if args.iemocap_test_session
            else [1, 2, 3, 4, 5]
        )
        bs = cfg["training"]["batch_size"]
        for sess in sessions:
            print(f"\n=== IEMOCAP LOSO-CV — hold-out session {sess} ===")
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
                shared_dim=cfg["model"]["shared_dim"],
                lora_rank=cfg["lora"]["rank"],
                lora_alpha=cfg["lora"]["alpha"],
                top_p=cfg["raci"]["top_p"],
                top_r=cfg["raci"]["top_r"],
                dialect_bonus=cfg["raci"]["dialect_bonus"],
                kb_index_path=args.kb_index,
            ).to(device)

            save_path = os.path.join(
                args.output_dir, f"araemogpt_iemocap_sess{sess}.pt"
            )
            train_one_fold(model, train_ld, val_ld, cfg, device,
                           save_path, num_classes)
    else:
        folds, _ = get_loaders(args.dataset, cfg, args)
        train_ld, val_ld = folds[0]
        model = AraEmoGPT(
            num_classes=num_classes,
            shared_dim=cfg["model"]["shared_dim"],
            lora_rank=cfg["lora"]["rank"],
            lora_alpha=cfg["lora"]["alpha"],
            top_p=cfg["raci"]["top_p"],
            top_r=cfg["raci"]["top_r"],
            dialect_bonus=cfg["raci"]["dialect_bonus"],
            kb_index_path=args.kb_index,
        ).to(device)

        save_path = os.path.join(args.output_dir,
                                 f"araemogpt_{args.dataset}_best.pt")
        train_one_fold(model, train_ld, val_ld, cfg, device,
                       save_path, num_classes)


if __name__ == "__main__":
    main()
