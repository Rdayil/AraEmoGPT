"""
eval_ablation.py
Reproduces Table IX: Ablation Study on IEMOCAP (%)
and Figure 6: Ablation bar chart (WA, IEMOCAP)

Each ablation configuration disables one component of AraEmoGPT.
Checkpoints for each configuration must be trained via train_ablation.py.
IEMOCAP uses Leave-One-Session-Out cross-validation (LOSO-CV, 5 sessions).

Ablation configurations (matching Table IX rows):
  full          — AraEmoGPT full model              WA=72.83
  no_cmgaf      — w/o CMGAF (simple concatenation)  WA=69.47
  no_raci       — w/o RACI (no retrieval)            WA=70.28
  no_hcet       — w/o HCET (no conv. tracker)        WA=70.91
  no_llm        — w/o LLM (MLP classifier)           WA=68.15
  no_gating     — w/o gating (standard attention)    WA=71.24
  no_arabert    — w/o AraBERT (mBERT instead)        WA=71.12
  no_wavlm      — w/o WavLM (openSMILE features)     WA=69.83
  text_only     — text only (AraBERT + LLM)          WA=67.45
  audio_only    — audio only (WavLM + LLM)           WA=64.28
"""

import os
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, cohen_kappa_score

from src.model import AraEmoGPT
from src.model.ablation_variants import (
    AraEmoGPT_NoCMGAF,
    AraEmoGPT_NoRACI,
    AraEmoGPT_NoHCET,
    AraEmoGPT_NoLLM,
    AraEmoGPT_NoGating,
    AraEmoGPT_NoAraBERT,
    AraEmoGPT_NoWavLM,
    AraEmoGPT_TextOnly,
    AraEmoGPT_AudioOnly,
)
from src.data.iemocap_dataset import IEMOCAPDataset
from src.utils.metrics import weighted_accuracy, unweighted_average_recall


# ── constants ─────────────────────────────────────────────────────────────────
IEMOCAP_CLASSES = ["angry", "happy", "sad", "neutral"]
NUM_CLASSES     = 4
SEED            = 42

# Table IX reference values (WA %)
PAPER_WA = {
    "full":       72.83,
    "no_cmgaf":   69.47,
    "no_raci":    70.28,
    "no_hcet":    70.91,
    "no_llm":     68.15,
    "no_gating":  71.24,
    "no_arabert": 71.12,
    "no_wavlm":   69.83,
    "text_only":  67.45,
    "audio_only": 64.28,
}

# Human-readable labels for Figure 6
LABELS = {
    "full":       "AraEmoGPT (full)",
    "no_cmgaf":   "w/o CMGAF",
    "no_raci":    "w/o RACI",
    "no_hcet":    "w/o HCET",
    "no_llm":     "w/o LLM",
    "no_gating":  "w/o gating",
    "no_arabert": "w/o AraBERT",
    "no_wavlm":   "w/o WavLM",
    "text_only":  "Text only",
    "audio_only": "Audio only",
}

MODEL_CLASSES = {
    "full":       AraEmoGPT,
    "no_cmgaf":   AraEmoGPT_NoCMGAF,
    "no_raci":    AraEmoGPT_NoRACI,
    "no_hcet":    AraEmoGPT_NoHCET,
    "no_llm":     AraEmoGPT_NoLLM,
    "no_gating":  AraEmoGPT_NoGating,
    "no_arabert": AraEmoGPT_NoAraBERT,
    "no_wavlm":   AraEmoGPT_NoWavLM,
    "text_only":  AraEmoGPT_TextOnly,
    "audio_only": AraEmoGPT_AudioOnly,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reproduce Table IX ablation study on IEMOCAP"
    )
    p.add_argument(
        "--checkpoints_dir",
        type=str,
        default="checkpoints/ablation",
        help="Directory containing one checkpoint per ablation config",
    )
    p.add_argument(
        "--iemocap_root",
        type=str,
        default="data/raw/iemocap",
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
    p.add_argument("--output_dir",  type=str, default="results/tables")
    p.add_argument("--figures_dir", type=str, default="results/figures")
    p.add_argument(
        "--configs",
        nargs="+",
        default=list(PAPER_WA.keys()),
        help="Which ablation configs to evaluate (default: all)",
    )
    return p.parse_args()


def loso_cv_evaluate(
    model_cls,
    config_path:      str,
    checkpoint_path:  str,
    iemocap_root:     str,
    batch_size:       int,
    device:           torch.device,
    num_classes:      int,
) -> dict:
    """
    Leave-One-Session-Out cross-validation over IEMOCAP sessions 1-5.
    Returns averaged metrics across all 5 folds.
    """
    sessions    = [1, 2, 3, 4, 5]
    session_wa  = []
    session_uar = []
    session_f1  = []

    for test_session in sessions:
        dataset = IEMOCAPDataset(
            root=iemocap_root,
            test_session=test_session,
            split="test",
            num_classes=num_classes,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            collate_fn=dataset.collate_fn,
        )
        model = model_cls.from_pretrained(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            num_classes=num_classes,
        )
        model.to(device)
        model.eval()

        all_preds, all_labels = [], []
        with torch.no_grad():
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

        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)

        session_wa.append(weighted_accuracy(y_true, y_pred, num_classes))
        session_uar.append(unweighted_average_recall(y_true, y_pred, num_classes))
        session_f1.append(
            f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
        )
        del model

    wa_mean  = float(np.mean(session_wa))
    uar_mean = float(np.mean(session_uar))
    f1_mean  = float(np.mean(session_f1))
    delta_wa = wa_mean - PAPER_WA.get("full", wa_mean)

    return {
        "WA (%)":       round(wa_mean,  2),
        "UAR (%)":      round(uar_mean, 2),
        "F1_macro (%)": round(f1_mean,  2),
        "DeltaWA":      round(delta_wa, 2),
    }


def plot_figure6(results: dict, figures_dir: str) -> None:
    """
    Figure 6: horizontal bar chart of WA per ablation config.
    IEEE 600 DPI, Times New Roman.
    """
    os.makedirs(figures_dir, exist_ok=True)
    plt.rcParams.update({
        "font.family":   "serif",
        "font.serif":    ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size":     10,
        "axes.titlesize":11,
        "axes.labelsize":10,
    })

    configs = list(results.keys())
    wa_vals = [results[c]["WA (%)"] for c in configs]
    labels  = [LABELS[c] for c in configs]
    colors  = ["#2166ac" if c == "full" else "#92c5de" for c in configs]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(labels, wa_vals, color=colors, edgecolor="black", linewidth=0.5)

    for bar, val in zip(bars, wa_vals):
        ax.text(
            bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%", va="center", ha="left", fontsize=9,
        )

    ax.set_xlabel("Weighted Accuracy (%)")
    ax.set_title(
        "Figure 6. Ablation study results — IEMOCAP\n"
        "(removing each AraEmoGPT component, WA metric)"
    )
    ax.set_xlim(60, 76)
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.7)
    fig.tight_layout()

    out_path = os.path.join(figures_dir, "figure6_ablation_study.png")
    fig.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 6 saved to: {out_path}")


def save_table_ix(results: dict, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "table_IX_ablation_results.csv")
    with open(out_path, "w") as f:
        f.write("Configuration,WA (%),UAR (%),F1_macro (%),DeltaWA\n")
        for cfg, m in results.items():
            f.write(
                f"{LABELS[cfg]},{m['WA (%)']},{m['UAR (%)']}"
                f",{m['F1_macro (%)']},{m['DeltaWA']}\n"
            )
    print(f"Table IX saved to: {out_path}")


def main() -> None:
    args   = parse_args()
    device = torch.device(args.device)
    set_seed(SEED)

    print("=" * 65)
    print("AraEmoGPT — Ablation Study on IEMOCAP (Table IX + Figure 6)")
    print("=" * 65)

    results = {}
    for cfg in args.configs:
        ckpt = os.path.join(args.checkpoints_dir, f"araemogpt_{cfg}.pt")
        if not os.path.exists(ckpt):
            print(f"  [SKIP] Checkpoint not found: {ckpt}")
            continue

        print(f"\nEvaluating config: {LABELS[cfg]}")
        metrics = loso_cv_evaluate(
            model_cls=MODEL_CLASSES[cfg],
            config_path=args.config,
            checkpoint_path=ckpt,
            iemocap_root=args.iemocap_root,
            batch_size=args.batch_size,
            device=device,
            num_classes=NUM_CLASSES,
        )
        results[cfg] = metrics
        paper_wa = PAPER_WA[cfg]
        print(
            f"  WA={metrics['WA (%)']:.2f}%  (paper: {paper_wa:.2f}%)  "
            f"UAR={metrics['UAR (%)']:.2f}%  F1={metrics['F1_macro (%)']:.2f}%"
        )

    if not results:
        print("\nNo checkpoints found. Train ablation models first with train_ablation.py")
        return

    # ── Table IX summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("Table IX — Ablation Study Results (IEMOCAP LOSO-CV)")
    print("=" * 65)
    print(f"{'Configuration':<30} {'WA':>6} {'UAR':>6} {'F1mac':>6} {'ΔWA':>6}")
    print("-" * 65)
    for cfg, m in results.items():
        delta = f"{m['DeltaWA']:+.2f}" if cfg != "full" else "  —"
        print(
            f"{LABELS[cfg]:<30} {m['WA (%)']:>6.2f} {m['UAR (%)']:>6.2f}"
            f" {m['F1_macro (%)']:>6.2f} {delta:>6}"
        )

    plot_figure6(results, args.figures_dir)
    save_table_ix(results, args.output_dir)


if __name__ == "__main__":
    main()
