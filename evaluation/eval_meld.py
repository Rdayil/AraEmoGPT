"""
eval_meld.py
Reproduces Table VII: Performance Comparison on MELD Dataset (%)
AraEmoGPT — Evaluation on MELD (9989/1109/2610 train/val/test split)

Metrics: WA, UAR, F1_macro, WF1, Cohen's Kappa
7 emotion classes: anger, disgust, fear, joy, neutral, sadness, surprise
"""

import os
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
)

# ── project imports ──────────────────────────────────────────────────────────
from src.model import AraEmoGPT
from src.data.meld_dataset import MELDDataset
from src.utils.metrics import weighted_accuracy, unweighted_average_recall


# ── constants ─────────────────────────────────────────────────────────────────
MELD_CLASSES = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
NUM_CLASSES   = len(MELD_CLASSES)       # 7
SEED          = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate AraEmoGPT on MELD test set")
    p.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/araemogpt_meld_best.pt",
        help="Path to trained model checkpoint",
    )
    p.add_argument(
        "--meld_root",
        type=str,
        default="data/raw/meld",
        help="Root directory of the MELD dataset",
    )
    p.add_argument(
        "--config",
        type=str,
        default="config/araemogpt_main.yaml",
        help="Path to model config YAML",
    )
    p.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Evaluation batch size",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device: cuda or cpu",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="results/tables",
        help="Directory to save CSV results",
    )
    return p.parse_args()


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> dict:
    """
    Computes WA, UAR, F1_macro, WF1, and Cohen's Kappa.
    Matches the metric definitions in Section VI of the paper.
    """
    # Weighted Accuracy: sum_k (N_k / N) * Acc_k
    wa = weighted_accuracy(y_true, y_pred, num_classes=num_classes)

    # UAR: arithmetic mean of per-class recall, class-frequency independent
    uar = unweighted_average_recall(y_true, y_pred, num_classes=num_classes)

    # Macro F1: unweighted mean of per-class F1
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0

    # Weighted F1: frequency-weighted mean of per-class F1
    wf1 = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0

    # Cohen's Kappa
    kappa = cohen_kappa_score(y_true, y_pred)

    return {
        "WA (%)":      round(wa,      2),
        "UAR (%)":     round(uar,     2),
        "F1_macro (%)":round(f1_macro,2),
        "WF1 (%)":     round(wf1,     2),
        "Kappa":       round(kappa,   3),
    }


@torch.no_grad()
def evaluate(
    model:      AraEmoGPT,
    loader:     DataLoader,
    device:     torch.device,
    num_classes:int,
) -> dict:
    model.eval()
    all_preds  = []
    all_labels = []

    for batch in loader:
        audio_feats = batch["audio"].to(device)       # (B, La, da)
        text_ids    = batch["text_ids"].to(device)    # (B, Lt)
        text_mask   = batch["text_mask"].to(device)   # (B, Lt)
        speaker_ids = batch["speaker_ids"].to(device) # (B,)
        labels      = batch["labels"].to(device)      # (B,)
        # utterance positions within each conversation (for HCET inter-turn)
        utt_indices = batch["utt_indices"].to(device) # (B,)

        logits = model(
            audio_feats=audio_feats,
            text_ids=text_ids,
            text_mask=text_mask,
            speaker_ids=speaker_ids,
            utt_indices=utt_indices,
        )                                             # (B, num_classes)

        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    y_pred = np.array(all_preds)
    y_true = np.array(all_labels)
    return compute_all_metrics(y_true, y_pred, num_classes)


def print_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_true, y_pred)
    header = " " * 10 + "  ".join(f"{c[:4]:>4}" for c in MELD_CLASSES)
    print(header)
    for i, row in enumerate(cm):
        label = f"{MELD_CLASSES[i][:8]:<8}"
        vals  = "  ".join(f"{v:>4}" for v in row)
        print(f"  {label}  {vals}")


def save_results(metrics: dict, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "table_VII_meld_results.csv")
    with open(out_path, "w") as f:
        f.write("Metric,Value\n")
        for k, v in metrics.items():
            f.write(f"{k},{v}\n")
    print(f"\nResults saved to: {out_path}")


def main() -> None:
    args   = parse_args()
    device = torch.device(args.device)
    set_seed(SEED)

    print("=" * 60)
    print("AraEmoGPT — MELD Evaluation (Table VII)")
    print("=" * 60)

    # ── load model ────────────────────────────────────────────────────────────
    print(f"\nLoading checkpoint: {args.checkpoint}")
    model = AraEmoGPT.from_pretrained(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        num_classes=NUM_CLASSES,
    )
    model.to(device)
    print(f"Model loaded. Trainable parameters: "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M")

    # ── load MELD test split ───────────────────────────────────────────────────
    # Standard split: train=9989, val=1109, test=2610
    print(f"\nLoading MELD test set from: {args.meld_root}")
    test_dataset = MELDDataset(
        root=args.meld_root,
        split="test",          # loads the 2610-utterance test partition
        num_classes=NUM_CLASSES,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=(args.device == "cuda"),
        collate_fn=test_dataset.collate_fn,
    )
    print(f"Test utterances: {len(test_dataset)}")

    # ── evaluate ──────────────────────────────────────────────────────────────
    print("\nRunning evaluation...")
    metrics = evaluate(model, test_loader, device, NUM_CLASSES)

    # ── print results (matching Table VII format) ─────────────────────────────
    print("\n" + "=" * 60)
    print("Results — Table VII (MELD Dataset)")
    print("=" * 60)
    print(f"  Weighted Accuracy (WA)       : {metrics['WA (%)']:>6.2f}%")
    print(f"  Unweighted Avg. Recall (UAR) : {metrics['UAR (%)']:>6.2f}%")
    print(f"  Macro F1                     : {metrics['F1_macro (%)']:>6.2f}%")
    print(f"  Weighted F1 (WF1)            : {metrics['WF1 (%)']:>6.2f}%")
    print(f"  Cohen's Kappa                : {metrics['Kappa']:>6.3f}")
    print("=" * 60)

    # Expected (from paper Table VII):
    # WA=67.52  UAR=55.73  F1_macro=63.18  WF1=66.89  Kappa=0.497
    print("\nExpected values (Table VII paper):")
    print("  WA=67.52  UAR=55.73  F1_macro=63.18  WF1=66.89  Kappa=0.497")

    # ── per-class breakdown ────────────────────────────────────────────────────
    # Collect raw predictions for confusion matrix
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            logits = model(
                audio_feats=batch["audio"].to(device),
                text_ids=batch["text_ids"].to(device),
                text_mask=batch["text_mask"].to(device),
                speaker_ids=batch["speaker_ids"].to(device),
                utt_indices=batch["utt_indices"].to(device),
            )
            all_preds.extend(logits.argmax(-1).cpu().numpy().tolist())
            all_labels.extend(batch["labels"].numpy().tolist())

    y_pred = np.array(all_preds)
    y_true = np.array(all_labels)

    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0) * 100.0
    print("\nPer-class F1 scores:")
    for cls, f1 in zip(MELD_CLASSES, per_class_f1):
        print(f"  {cls:<10}: {f1:.2f}%")

    print("\nConfusion Matrix:")
    print_confusion_matrix(y_true, y_pred)

    # ── save ──────────────────────────────────────────────────────────────────
    save_results(metrics, args.output_dir)


if __name__ == "__main__":
    main()
