"""
eval_topR_sensitivity.py
Reproduces Figure 7: Top-R sensitivity analysis
WA vs. number of retrieved exemplars (R) across IEMOCAP, MELD, ArPanEmo

From paper Section VI: performance improves from R=1 to R=5,
peaks at R=5 for all datasets, then levels off or slightly drops for R>7.
ArPanEmo shows the highest improvement (3.18%) due to Arabic-specific KB.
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

from src.model import AraEmoGPT
from src.data.iemocap_dataset  import IEMOCAPDataset
from src.data.meld_dataset      import MELDDataset
from src.data.arpanemo_dataset  import ArPanEmoDataset
from src.utils.metrics          import weighted_accuracy


# ── constants ─────────────────────────────────────────────────────────────────
SEED    = 42
TOP_R_VALUES = [1, 2, 3, 5, 7, 10, 15]   # R values to sweep

DATASET_CFG = {
    "IEMOCAP": {
        "num_classes": 4,
        "checkpoint":  "checkpoints/araemogpt_iemocap_best.pt",
        "color":       "#2166ac",
        "marker":      "o",
    },
    "MELD": {
        "num_classes": 7,
        "checkpoint":  "checkpoints/araemogpt_meld_best.pt",
        "color":       "#d6604d",
        "marker":      "s",
    },
    "ArPanEmo": {
        "num_classes": 10,
        "checkpoint":  "checkpoints/araemogpt_arpanemo_best.pt",
        "color":       "#4dac26",
        "marker":      "^",
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Top-R sensitivity analysis — Figure 7"
    )
    p.add_argument("--config",        type=str, default="config/araemogpt_main.yaml")
    p.add_argument("--kb_index",      type=str, default="knowledge_base/faiss_index")
    p.add_argument("--iemocap_root",  type=str, default="data/raw/iemocap")
    p.add_argument("--meld_root",     type=str, default="data/raw/meld")
    p.add_argument("--arpanemo_root", type=str, default="data/raw/arpanemo")
    p.add_argument("--batch_size",    type=int, default=16)
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--output_dir",  type=str, default="results/tables")
    p.add_argument("--figures_dir", type=str, default="results/figures")
    p.add_argument(
        "--top_r_values",
        nargs="+",
        type=int,
        default=TOP_R_VALUES,
        help="List of Top-R values to evaluate",
    )
    return p.parse_args()


def get_test_loader(dataset_name: str, roots: dict, num_classes: int,
                    batch_size: int) -> DataLoader:
    if dataset_name == "IEMOCAP":
        # LOSO-CV: use session 5 as test (representative fold)
        ds = IEMOCAPDataset(
            root=roots["iemocap"], test_session=5,
            split="test", num_classes=num_classes,
        )
    elif dataset_name == "MELD":
        ds = MELDDataset(
            root=roots["meld"], split="test", num_classes=num_classes,
        )
    else:  # ArPanEmo
        ds = ArPanEmoDataset(
            root=roots["arpanemo"], split="test",
            num_classes=num_classes, tts_audio=True,
        )
    return DataLoader(
        ds, batch_size=batch_size, shuffle=False,
        num_workers=2, collate_fn=ds.collate_fn,
    )


@torch.no_grad()
def evaluate_at_top_r(
    model:       AraEmoGPT,
    loader:      DataLoader,
    device:      torch.device,
    top_r:       int,
    num_classes: int,
) -> float:
    """Evaluate WA with RACI restricted to top_r retrieved exemplars."""
    model.eval()
    model.raci.set_top_r(top_r)   # RACI module exposes this setter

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

    return weighted_accuracy(
        np.array(all_labels), np.array(all_preds), num_classes
    )


def plot_figure7(
    top_r_values: list,
    wa_curves:    dict,
    figures_dir:  str,
) -> None:
    """
    Figure 7: line plot of WA vs Top-R for all three datasets.
    IEEE 600 DPI, Times New Roman.
    """
    os.makedirs(figures_dir, exist_ok=True)
    plt.rcParams.update({
        "font.family":   "serif",
        "font.serif":    ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size":     10,
        "axes.titlesize":11,
        "axes.labelsize":10,
        "legend.fontsize":9,
    })

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, wa_list in wa_curves.items():
        cfg = DATASET_CFG[name]
        ax.plot(
            top_r_values, wa_list,
            color=cfg["color"], marker=cfg["marker"],
            linewidth=1.5, markersize=5, label=name,
        )
        # Mark the optimal R=5 point
        idx5 = top_r_values.index(5) if 5 in top_r_values else None
        if idx5 is not None:
            ax.annotate(
                f"R=5\n{wa_list[idx5]:.1f}%",
                xy=(5, wa_list[idx5]),
                xytext=(5.4, wa_list[idx5] - 0.8),
                fontsize=7, color=cfg["color"],
                arrowprops=dict(arrowstyle="->", color=cfg["color"], lw=0.8),
            )

    ax.set_xlabel("Number of retrieved exemplars (Top-R)")
    ax.set_ylabel("Weighted Accuracy (%)")
    ax.set_title(
        "Figure 7. Top-R sensitivity — WA vs. retrieved exemplars\n"
        "(IEMOCAP, MELD, ArPanEmo)"
    )
    ax.set_xticks(top_r_values)
    ax.legend()
    ax.grid(linestyle="--", linewidth=0.4, alpha=0.6)
    fig.tight_layout()

    out_path = os.path.join(figures_dir, "figure7_topR_sensitivity.png")
    fig.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 7 saved to: {out_path}")


def save_csv(top_r_values: list, wa_curves: dict, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "figure7_topR_sensitivity_data.csv")
    with open(out_path, "w") as f:
        header = "Top-R," + ",".join(wa_curves.keys())
        f.write(header + "\n")
        for i, r in enumerate(top_r_values):
            row = str(r) + "," + ",".join(
                f"{wa_curves[n][i]:.2f}" for n in wa_curves
            )
            f.write(row + "\n")
    print(f"Figure 7 data saved to: {out_path}")


def main() -> None:
    args   = parse_args()
    device = torch.device(args.device)
    set_seed(SEED)

    roots = {
        "iemocap":  args.iemocap_root,
        "meld":     args.meld_root,
        "arpanemo": args.arpanemo_root,
    }

    print("=" * 60)
    print("AraEmoGPT — Top-R Sensitivity Analysis (Figure 7)")
    print("=" * 60)

    wa_curves = {}

    for name, cfg in DATASET_CFG.items():
        ckpt = cfg["checkpoint"]
        if not os.path.exists(ckpt):
            print(f"  [SKIP] {name}: checkpoint not found at {ckpt}")
            continue

        print(f"\nDataset: {name}")
        model = AraEmoGPT.from_pretrained(
            config_path=args.config,
            checkpoint_path=ckpt,
            num_classes=cfg["num_classes"],
            kb_index_path=args.kb_index,
        )
        model.to(device)

        loader = get_test_loader(name, roots, cfg["num_classes"], args.batch_size)
        wa_list = []

        for r in args.top_r_values:
            wa = evaluate_at_top_r(model, loader, device, r, cfg["num_classes"])
            wa_list.append(wa)
            print(f"  Top-R={r:>2}  WA={wa:.2f}%")

        wa_curves[name] = wa_list
        del model

    if not wa_curves:
        print("\nNo checkpoints found. Run training scripts first.")
        return

    plot_figure7(args.top_r_values, wa_curves, args.figures_dir)
    save_csv(args.top_r_values, wa_curves, args.output_dir)

    print("\nSummary — peak WA per dataset (expected R=5):")
    for name, wa_list in wa_curves.items():
        best_r = args.top_r_values[int(np.argmax(wa_list))]
        best_wa = max(wa_list)
        print(f"  {name:<12}: best WA={best_wa:.2f}% at R={best_r}")


if __name__ == "__main__":
    main()
