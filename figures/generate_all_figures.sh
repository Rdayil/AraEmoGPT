#!/bin/bash
# generate_all_figures.sh
# Runs all evaluation and figure-generation scripts in correct order.
# Run from repo root: bash figures/generate_all_figures.sh

set -e
echo "=== AraEmoGPT — Generating All Tables and Figures ==="

echo "[1/7] Table VI + Figure 3 + Figure 9 — IEMOCAP"
python evaluation/eval_iemocap.py \
    --config config/araemogpt_main.yaml \
    --iemocap_root data/raw/iemocap \
    --output_dir results/tables \
    --figures_dir results/figures

echo "[2/7] Table VII + Figure 4 — MELD"
python evaluation/eval_meld.py \
    --config config/araemogpt_main.yaml \
    --meld_root data/raw/meld \
    --output_dir results/tables

echo "[3/7] Table VIII + Figure 5 — ArPanEmo"
python evaluation/eval_arpanemo.py \
    --config config/araemogpt_main.yaml \
    --arpanemo_root data/raw/arpanemo \
    --kb_index knowledge_base/faiss_index \
    --output_dir results/tables \
    --figures_dir results/figures

echo "[4/7] Table IX + Figure 6 — Ablation"
python evaluation/eval_ablation.py \
    --config config/araemogpt_main.yaml \
    --iemocap_root data/raw/iemocap \
    --output_dir results/tables \
    --figures_dir results/figures

echo "[5/7] Figure 7 — Top-R sensitivity"
python evaluation/eval_topR_sensitivity.py \
    --config config/araemogpt_main.yaml \
    --iemocap_root  data/raw/iemocap \
    --meld_root     data/raw/meld \
    --arpanemo_root data/raw/arpanemo \
    --output_dir    results/tables \
    --figures_dir   results/figures

echo "[6/7] Table XI — Cross-dataset transfer"
python evaluation/eval_cross_dataset_transfer.py \
    --config config/araemogpt_main.yaml \
    --iemocap_root  data/raw/iemocap \
    --meld_root     data/raw/meld \
    --arpanemo_root data/raw/arpanemo \
    --output_dir    results/tables

echo "[7/7] Table XII + Figure 8 — Efficiency"
python evaluation/eval_efficiency.py \
    --config config/araemogpt_main.yaml \
    --output_dir  results/tables \
    --figures_dir results/figures

echo ""
echo "--- Standalone figure scripts ---"
python figures/generate_fig2_architecture.py \
    --figures_dir results/figures
python figures/generate_fig5_confusion_matrices.py \
    --figures_dir results/figures
python figures/generate_fig9_per_class_f1.py \
    --figures_dir results/figures
python figures/generate_fig10_attention_heatmap.py \
    --figures_dir results/figures

echo ""
echo "=== All done ==="
echo "Tables: results/tables/"
echo "Figures: results/figures/"
ls results/tables/*.csv 2>/dev/null | wc -l | xargs -I{} echo "  {} CSV files"
ls results/figures/*.png 2>/dev/null | wc -l | xargs -I{} echo "  {} PNG files (600 DPI)"
