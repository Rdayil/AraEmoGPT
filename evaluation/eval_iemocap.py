"""
eval_iemocap.py
Reproduces Table VI: Performance Comparison on IEMOCAP Dataset (%)
AraEmoGPT — Evaluation on IEMOCAP (Leave-One-Session-Out Cross-Validation)

Metrics: WA, UAR, F1_macro, WF1
4 emotion classes: anger, happiness, sadness, neutral
Also produces the per-class F1 breakdown used in Figure 9 and the raw/
normalized confusion matrices used in Figure 5's IEMOCAP companion plot.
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
    confusion_matrix,
)

# ── project imports ──────────────────────────────────────────────────────────
from src.model import AraEmoGPT
from src.data.iemocap_dataset import IEMOCAPDataset
from src.utils.metrics import weighted_accuracy, unweighted_average_recall


# ── constants ─────────────────────────────────────────────────────────────────
IEMOCAP_CLASSES = ["anger", "happiness", "sadness", "neutral"]
NUM_CLASSES     = len(IEMOCAP_CLASSES)   # 4
SEED            = 42
SESSIONS        = [1, 2, 3, 4, 5]        # LOSO-CV: 5 sessions


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate AraEmoGPT on IEMOCAP (LOSO-CV)")
    p.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints/iemocap_loso",
        help="Directory containing one checkpoint per held-out session "
             "(e.g. araemogpt_session{1..5}_best.pt)",
    )
    p.add_argument(
        "--iemocap_root",
        type=str,
        default="data/raw/iemocap",
        help="Root directory of the IEMOCAP dataset",
    )
    p.add_argument(
        "--config",
        type=str,
        default="config/araemogpt_main.yaml",
        help="Path to model config YAML",
    )
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--output_dir", type=str, default="results/tables")
    p.add_argument("--figures_dir", type=str, default="results/figures")
    return p.parse_args()


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict:
    """WA, UAR, F1_macro, WF1 — matches Section VI metric definitions."""
    wa       = weighted_accuracy(y_true, y_pred, num_classes=num_classes)
    uar      = unweighted_average_recall(y_true, y_pred, num_classes=num_classes)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    wf1      = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0
    return {
        "WA (%)":       round(wa, 2),
        "UAR (%)":      round(uar, 2),
        "F1_macro (%)": round(f1_macro, 2),
        "WF1 (%)":      round(wf1, 2),
    }


@torch.no_grad()
def evaluate_session(model: AraEmoGPT, loader: DataLoader, device: torch.device) -> tuple:
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        logits = model(
            audio_feats=batch["audio"].to(device),
            text_ids=batch["text_ids"].to(device),
            text_mask=batch["text_mask"].to(device),
            speaker_ids=batch["speaker_ids"].to(device),
            utt_indices=batch["utt_indices"].to(device),
        )
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(batch["labels"].cpu().numpy().tolist())
    return np.array(all_labels), np.array(all_preds)


def save_results(metrics: dict, per_class_f1: np.ndarray, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "table_VI_iemocap_results.csv")
    with open(out_path, "w") as f:
        f.write("Metric,Value\n")
        for k, v in metrics.items():
            f.write(f"{k},{v}\n")
        for cls, f1 in zip(IEMOCAP_CLASSES, per_class_f1):
            f.write(f"F1_{cls},{f1:.2f}\n")
    print(f"\nResults saved to: {out_path}")


def main() -> None:
    args   = parse_args()
    device = torch.device(args.device)
    set_seed(SEED)

    print("=" * 60)
    print("AraEmoGPT — IEMOCAP Evaluation (Table VI, LOSO-CV)")
    print("=" * 60)

    # ── LOSO-CV: evaluate once per held-out session, pool predictions ────────
    all_y_true, all_y_pred = [], []
    for session in SESSIONS:
        ckpt_path = os.path.join(
            args.checkpoint_dir, f"araemogpt_session{session}_best.pt"
        )
        print(f"\n[Session {session}] Loading checkpoint: {ckpt_path}")
        model = AraEmoGPT.from_pretrained(
            config_path=args.config,
            checkpoint_path=ckpt_path,
            num_classes=NUM_CLASSES,
        )
        model.to(device)

        test_dataset = IEMOCAPDataset(
            root=args.iemocap_root,
            split=f"session{session}",   # held-out session acts as test fold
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
        y_true, y_pred = evaluate_session(model, test_loader, device)
        all_y_true.append(y_true)
        all_y_pred.append(y_pred)

    y_true = np.concatenate(all_y_true)
    y_pred = np.concatenate(all_y_pred)

    # ── pooled metrics across all 5 held-out folds ────────────────────────────
    metrics = compute_all_metrics(y_true, y_pred, NUM_CLASSES)

    print("\n" + "=" * 60)
    print("Results — Table VI (IEMOCAP Dataset, pooled over LOSO-CV folds)")
    print("=" * 60)
    print(f"  Weighted Accuracy (WA)       : {metrics['WA (%)']:>6.2f}%")
    print(f"  Unweighted Avg. Recall (UAR) : {metrics['UAR (%)']:>6.2f}%")
    print(f"  Macro F1                     : {metrics['F1_macro (%)']:>6.2f}%")
    print(f"  Weighted F1 (WF1)            : {metrics['WF1 (%)']:>6.2f}%")
    print("=" * 60)

    # Expected (from paper Table VI / Section VI.A):
    print("\nExpected values (Table VI paper):")
    print("  WA=72.83  UAR=71.15  F1_macro=71.96")

    # ── per-class F1 (feeds Figure 9) ──────────────────────────────────────
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0) * 100.0
    print("\nPer-class F1 scores (Figure 9):")
    for cls, f1 in zip(IEMOCAP_CLASSES, per_class_f1):
        print(f"  {cls:<10}: {f1:.2f}%")
    print("\nExpected (paper): anger=76.31  happiness=68.42  sadness=74.18")

    # ── confusion matrix (feeds Figure 5's IEMOCAP panel) ────────────────────
    cm = confusion_matrix(y_true, y_pred)
    os.makedirs(args.figures_dir, exist_ok=True)
    np.save(os.path.join(args.output_dir, "iemocap_preds.npy"), y_pred)
    np.save(os.path.join(args.output_dir, "iemocap_labels.npy"), y_true)
    print("\nConfusion matrix:\n", cm)

    save_results(metrics, per_class_f1, args.output_dir)


if __name__ == "__main__":
    main()
