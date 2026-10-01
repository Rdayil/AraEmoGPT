"""
figures/generate_fig2_architecture.py
Regenerates Figure 2: the AraEmoGPT system architecture diagram —
Multimodal Input -> CMGAF -> RACI -> HCET -> LLM-Guided Classifier.

This script was previously missing from the reproducibility package even
though Figure 2 was the figure most recently revised in the manuscript.
It draws the five-panel block diagram purely with matplotlib patches/text
(no external image assets), so the figure can be regenerated from scratch
and kept in sync if any module's labeling or sub-components change.

Panel content is pinned to the manuscript's own definitions:
  - CMGAF = Cross-Modal Gated Attention Fusion   (Eq. 12-18)
  - RACI  = Retrieval-Augmented Context Injection (Eq. 24-28)   [not
            "Residual-Attention Context Integration" — that label was an
            error in an earlier draft of this figure, flagged during
            review, and must not be reintroduced]
  - HCET  = Hierarchical Conversational Emotion Tracker (Eq. 19-21),
            explicitly including the BiGRU intra-turn encoder — a
            previous draft of this figure omitted it, which was also
            flagged during review.

Usage:
    python figures/generate_fig2_architecture.py --figures_dir results/figures
"""

import os
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--figures_dir", type=str, default="results/figures")
    p.add_argument("--dpi", type=int, default=600)
    return p.parse_args()


PANELS = [
    ("Multimodal Input", "#dbe9f6", [
        "Raw Arabic speech waveform -> WavLM-Large encoder",
        "A_i^agg in R^(La x da), d_a = 1024",
        "Arabic text transcription -> AraBERT v2 encoder",
        "T_i in R^(Lt x dt), d_t = 768",
        "No temporal pooling — full sequence preserved.",
    ]),
    ("CMGAF\nCross-Modal Gated Attention Fusion", "#fde3c8", [
        "Projection layers: acoustic frames -> W_a, text tokens -> W_t",
        "Linear projection to shared d = 512",
        "Bidirectional cross-attention: C_(a->t), C_(t->a)",
        "Adaptive gating g_a, g_t in [0,1] — suppresses noisy modality",
    ]),
    ("RACI\nRetrieval-Augmented Context Injection", "#d9f0d6", [
        "Arabic emotion knowledge base — 12,847 exemplars",
        "(KSUEmotions ~1,380 + KEDAS 5,000 + ArPanEmo train-split 647,",
        " post SHA-256 + cosine-0.92 dedup)",
        "FAISS IVF-PQ approximate nearest-neighbor search",
        "Stage 1: Top-P = 50 candidate retrieval (cosine similarity)",
        "Stage 2: Top-R = 5 reranking + dialect-aware bonus (beta)",
        "Attention-weighted aggregation -> context injection (LayerNorm)",
        "Top-5 retrieval precision: 84.2% on 500-utterance held-out set",
    ]),
    ("HCET\nHierarchical Conversational Emotion Tracker", "#e3dff6", [
        "Intra-turn: BiGRU encoder",
        "  h_i(fwd) = GRU_fwd(f_i),  h_i(bwd) = GRU_bwd(f_i)",
        "  h_i^intra = [h_i(fwd); h_i(bwd)]",
        "Inter-turn: speaker-aware Transformer, multi-head self-attention",
        "  p_i^spk learnable speaker embedding, p_i^pos sinusoidal pos. enc.",
    ]),
    ("LLM-Guided Classifier", "#fbe8c6", [
        "AceGPT-7B backbone — Arabic-localized LLM",
        "LoRA adapters: r = 16, alpha = 32",
        "Trainable params: 894.2M — 87.5% reduction vs. full fine-tuning",
        "MLP projection + softmax -> emotion class y_hat",
    ]),
]


def main():
    args = parse_args()
    os.makedirs(args.figures_dir, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 7.5,
    })

    n = len(PANELS)
    fig, axes = plt.subplots(1, n, figsize=(22, 9))
    fig.suptitle(
        "Figure 2. Proposed AraEmoGPT framework: multimodal feature "
        "extraction, Cross-Modal Gated Attention Fusion (CMGAF),\n"
        "Retrieval-Augmented Context Injection (RACI), Hierarchical "
        "Conversational Emotion Tracker (HCET), and LLM-guided emotion "
        "classification.",
        fontsize=10, fontweight="bold", y=0.99,
    )

    for ax, (title, color, bullets) in zip(axes, PANELS):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.02, 0.02), 0.96, 0.96,
            boxstyle="round,pad=0.02",
            linewidth=1.2, edgecolor="black", facecolor=color,
        ))
        ax.text(0.5, 0.93, title, ha="center", va="top",
                fontsize=9, fontweight="bold", wrap=True)
        y = 0.80
        for b in bullets:
            ax.text(0.06, y, f"- {b}", ha="left", va="top",
                     fontsize=6.3, wrap=True)
            y -= 0.09

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    out_path = os.path.join(args.figures_dir, "figure2_architecture.png")
    # interpolation is irrelevant for a vector-style patch/text figure (no
    # imshow raster content), but dpi is what determines print sharpness —
    # export well above the IEEE 300 dpi minimum.
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    print(f"Figure 2 saved to: {out_path} at {args.dpi} dpi")

    # Sanity check: confirm the saved raster actually carries the requested
    # DPI in its own metadata, so this can't silently regress the way the
    # Word-embedded copy did in earlier rounds.
    from PIL import Image
    im = Image.open(out_path)
    saved_dpi = im.info.get("dpi", "unknown")
    print(f"Verification — pixel size: {im.size}, embedded dpi metadata: {saved_dpi}")
    if isinstance(saved_dpi, tuple) and saved_dpi[0] < 300:
        print("WARNING: saved DPI metadata is below the 300 dpi journal minimum.")


if __name__ == "__main__":
    main()
