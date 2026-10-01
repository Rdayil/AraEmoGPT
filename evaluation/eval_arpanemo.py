"""
eval_arpanemo.py
Reproduces Table VIII: Performance Comparison on ArPanEmo Dataset (%)
AraEmoGPT — Evaluation on ArPanEmo (70/15/15 train/val/test split)

IMPORTANT NOTE (mirrors paper Section VI):
ArPanEmo uses TTS-synthesized Arabic speech (not naturally recorded).
Results should NOT be interpreted as performance on natural Arabic
conversational speech. ArPanEmo retrieval exemplars are drawn
exclusively from the training split (70%); validation and test
splits are withheld from the knowledge-base index throughout.

Metrics: WA, UAR, F1_macro, WF1, Cohen's Kappa
10 emotion classes (ArPanEmo fine-grained): anger, happiness, sadness,
fear, disgust, neutral, surprise, anticipation, trust, optimism.
Note: only the 7 classes present in the unified KB taxonomy are used
for per-class reporting; the 3 unmapped classes (anticipation, trust,
optimism, contempt) are evaluated but noted as out-of-KB.
"""

import os
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.model import AraEmoGPT
from src.data.arpanemo_dataset import ArPanEmoDataset
from src.utils.metrics import weighted_accuracy, unweighted_average_recall


# ── constants ─────────────────────────────────────────────────────────────────
ARPANEMO_CLASSES = [
    "anger", "happiness", "sadness", "fear",
    "disgust", "neutral", "surprise",
    "anticipation", "trust", "optimism",
]
NUM_CLASSES = len(ARPANEMO_CLASSES)   # 10
SEED        = 42

# Classes present in the 7-class unified KB taxonomy
KB_CLASSES = ["anger", "happiness", "sadness", "fear", "disgust", "neutral", "surprise"]
KB_IDX     = [ARPANEMO_CLASSES.index(c) for c in KB_CLASSES]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate AraEmoGPT on ArPanEmo test set (Table VIII)"
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/araemogpt_arpanemo_best.pt",
    )
    p.add_argument(
        "--arpanemo_root",
        type=str,
        default="data/raw/arpanemo",
        help="Root directory of ArPanEmo (with TTS-synthesized audio)",
    )
    p.add_argument(
        "--kb_index",
        type=str,
        default="knowledge_base/faiss_index",
        help="Path to FAISS IVF-PQ knowledge-base index (for RACI)",
    )
    p.add_argument(
        "--config",
        type=str,
        default="config/araemogpt_main.yaml",
    )
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--output_dir", type=str, default="results/tables")
    p.add_argument("--figures_dir", type=str, default="results/figures")
    p.add_argument(
        "--plot_confusion",
        action="store_true",
        default=True,
        help="Save confusion matrix figures (Figure 5 in paper)",
    )
    return p.parse_args()


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> dict:
    wa      = weighted_accuracy(y_true, y_pred, num_classes=num_classes)
    uar     = unweighted_average_recall(y_true, y_pred, num_classes=num_classes)
    f1_mac  = f1_score(y_true, y_pred, average="macro",    zero_division=0) * 100.0
    wf1     = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0
    kappa   = cohen_kappa_score(y_true, y_pred)
    return {
        "WA (%)":       round(wa,     2),
        "UAR (%)":      round(uar,    2),
        "F1_macro (%)": round(f1_mac, 2),
        "WF1 (%)":      round(wf1,    2),
        "Kappa":        round(kappa,  3),
    }


def save_confusion_matrices(
    y_true:     np.ndarray,
    y_pred:     np.ndarray,
    class_names:list,
    figures_dir:str,
) -> None:
    """
    Saves Figure 5 (paper): raw + normalized confusion matrices on ArPanEmo.
    Uses IEEE-compliant 600 DPI, Times New Roman font.
    """
    os.makedirs(figures_dir, exist_ok=True)
    plt.rcParams.update({
        "font.family":  "serif",
        "font.serif":   ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size":    9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
    })

    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Raw counts
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=axes[0], colorbar=True, cmap="Blues", xticks_rotation=45)
    axes[0].set_title("AraEmoGPT — ArPanEmo confusion matrix (counts)")

    # Normalized (per-class prediction rates)
    disp_norm = ConfusionMatrixDisplay(
        confusion_matrix=np.round(cm_norm, 2), display_labels=class_names
    )
    disp_norm.plot(ax=axes[1], colorbar=True, cmap="Blues", xticks_rotation=45)
    axes[1].set_title("AraEmoGPT — ArPanEmo normalized confusion matrix")

    fig.tight_layout()
    out_path = os.path.join(figures_dir, "figure5_arpanemo_confusion_matrices.png")
    fig.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 5 saved to: {out_path}")


@torch.no_grad()
def run_inference(
    model:   AraEmoGPT,
    loader:  DataLoader,
    device:  torch.device,
) -> tuple:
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
        all_preds.extend(logits.argmax(-1).cpu().numpy().tolist())
        all_labels.extend(batch["labels"].numpy().tolist())
    return np.array(all_labels), np.array(all_preds)


def save_results(metrics: dict, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "table_VIII_arpanemo_results.csv")
    with open(out_path, "w") as f:
        f.write("Metric,Value\n")
        for k, v in metrics.items():
            f.write(f"{k},{v}\n")
    print(f"Results saved to: {out_path}")


def main() -> None:
    args   = parse_args()
    device = torch.device(args.device)
    set_seed(SEED)

    print("=" * 60)
    print("AraEmoGPT — ArPanEmo Evaluation (Table VIII)")
    print("=" * 60)
    print(
        "\nNOTE: ArPanEmo uses TTS-synthesized Arabic speech.\n"
        "Results reflect TTS acoustic conditions, not natural\n"
        "conversational Arabic speech (see paper Section VI).\n"
    )

    # ── load model ─────────────────────────────────────────────────────────────
    print(f"Loading checkpoint: {args.checkpoint}")
    model = AraEmoGPT.from_pretrained(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        num_classes=NUM_CLASSES,
        kb_index_path=args.kb_index,   # RACI uses KB at inference
    )
    model.to(device)

    # ── load ArPanEmo test split (15% = ~1,669 utterances) ────────────────────
    print(f"Loading ArPanEmo test set from: {args.arpanemo_root}")
    test_dataset = ArPanEmoDataset(
        root=args.arpanemo_root,
        split="test",
        num_classes=NUM_CLASSES,
        tts_audio=True,    # use synthesized audio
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

    # ── inference ──────────────────────────────────────────────────────────────
    print("\nRunning inference...")
    y_true, y_pred = run_inference(model, test_loader, device)

    # ── metrics ────────────────────────────────────────────────────────────────
    metrics = compute_all_metrics(y_true, y_pred, NUM_CLASSES)

    print("\n" + "=" * 60)
    print("Results — Table VIII (ArPanEmo Dataset)")
    print("=" * 60)
    print(f"  Weighted Accuracy (WA)       : {metrics['WA (%)']:>6.2f}%")
    print(f"  Unweighted Avg. Recall (UAR) : {metrics['UAR (%)']:>6.2f}%")
    print(f"  Macro F1                     : {metrics['F1_macro (%)']:>6.2f}%")
    print(f"  Weighted F1 (WF1)            : {metrics['WF1 (%)']:>6.2f}%")
    print(f"  Cohen's Kappa                : {metrics['Kappa']:>6.3f}")
    print("=" * 60)
    print("\nExpected values (Table VIII paper):")
    print("  WA=74.61  UAR=63.89  F1_macro=68.47  WF1=73.72  Kappa=0.563")

    # ── per-class F1 ──────────────────────────────────────────────────────────
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0) * 100.0
    print("\nPer-class F1 scores:")
    for cls, f1 in zip(ARPANEMO_CLASSES, per_class_f1):
        kb_flag = "" if cls in KB_CLASSES else "  [out-of-KB]"
        print(f"  {cls:<14}: {f1:.2f}%{kb_flag}")

    # ── confusion matrices (Figure 5) ─────────────────────────────────────────
    if args.plot_confusion:
        save_confusion_matrices(
            y_true, y_pred, ARPANEMO_CLASSES, args.figures_dir
        )

    save_results(metrics, args.output_dir)


if __name__ == "__main__":
    main()
