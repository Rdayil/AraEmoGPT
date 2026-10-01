# Reproducing All Results

This document provides step-by-step instructions to regenerate every
table and figure number reported in the paper.

## Prerequisites

- Conda environment `araemogpt` installed (`conda env create -f environment.yml`)
- All datasets downloaded (`bash data/download_scripts/get_*.sh`)
- Trained checkpoints in `checkpoints/` (or use provided download links)

---

## Step 1 — Data preparation

```bash
# Synthesize ArPanEmo audio (TTS)
python data/preprocessing/tts_synthesis_arpanemo.py \
    --arpanemo_root data/raw/arpanemo --split all

# SHA-256 exact deduplication
python data/preprocessing/dedup_sha256.py \
    --input_jsonl  knowledge_base/kb_raw.jsonl \
    --output_jsonl knowledge_base/kb_sha256_dedup.jsonl

# Semantic cosine deduplication (threshold=0.92, prevents leakage)
python data/preprocessing/dedup_semantic_cosine.py \
    --kb_jsonl      knowledge_base/kb_sha256_dedup.jsonl \
    --val_test_jsonl data/raw/arpanemo/val_with_audio.jsonl \
                     data/raw/arpanemo/test_with_audio.jsonl \
    --output_jsonl  knowledge_base/kb_semantic_dedup.jsonl \
    --threshold 0.92
```

## Step 2 — Build knowledge base

```bash
python knowledge_base/build_kb_index.py \
    --arpanemo_root    data/raw/arpanemo \
    --ksuemotions_root data/raw/ksuemotions \
    --kedas_root       data/raw/kedas \
    --output_dir       knowledge_base/

# Expected: 12,847 exemplars
# Validate (expected: 84.2% top-5 precision)
python knowledge_base/validate_retrieval.py \
    --kb_index knowledge_base/faiss_index \
    --arpanemo_root data/raw/arpanemo --n_val 500
```

## Step 3 — Training

```bash
# IEMOCAP (LOSO-CV, all 5 folds)
python training/train.py --config config/araemogpt_main.yaml --dataset iemocap

# MELD
python training/train.py --config config/araemogpt_main.yaml --dataset meld

# ArPanEmo
python training/train.py --config config/araemogpt_main.yaml --dataset arpanemo

# Ablation variants (Table IX)
python training/train_ablation.py --config config/araemogpt_main.yaml

# LoRA rank sweep (Section VI)
python training/train_lora_rank_sweep.py --sweep_config config/lora_sweep_config.yaml
```

## Step 4 — Evaluation (Tables and Figures)

| Script | Reproduces |
|---|---|
| `evaluation/eval_iemocap.py` | Table VI, Figure 3, Figure 9 |
| `evaluation/eval_meld.py` | Table VII, Figure 4 |
| `evaluation/eval_arpanemo.py` | Table VIII, Figure 5 |
| `evaluation/eval_ablation.py` | Table IX, Figure 6 |
| `evaluation/eval_topR_sensitivity.py` | Figure 7 |
| `evaluation/eval_cross_dataset_transfer.py` | Table X, Table XI |
| `evaluation/eval_efficiency.py` | Table XII, Figure 8 |
| `figures/generate_fig9_per_class_f1.py` | Figure 9 |
| `figures/generate_fig10_attention_heatmap.py` | Figure 10 |

```bash
# Run all at once
bash figures/generate_all_figures.sh
```

## Step 5 — Verify against paper

All evaluation scripts print both measured values and expected
paper values side-by-side. Numerical differences of ≤ 0.1% WA
are expected due to floating-point non-determinism across hardware.
Differences > 1% indicate a configuration mismatch — check that
the correct checkpoint and config are being used.

## Hardware notes

- All paper results were obtained on 4 × NVIDIA A100 80 GB.
- Consumer GPU (RTX 3090): training is feasible with `--batch_size 4`
  and gradient accumulation; inference latency ~210 ms vs 89 ms (A100).
- CPU-only: supported but slow (~4–6 s/utterance inference).
