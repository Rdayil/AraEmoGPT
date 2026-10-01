# AraEmoGPT — Reproducibility Package

**Paper:** LLM-Guided Multimodal Emotion Recognition from Synthesized Arabic Speech with Retrieval-Augmented Context  
**Target:** IEEE Access  
**Framework components:** CMGAF · RACI · HCET · AceGPT-7B + LoRA

---

## Hardware used

| Resource | Spec |
|---|---|
| GPU (training) | 4 × NVIDIA A100 80 GB |
| GPU (consumer latency) | NVIDIA RTX 3090 (~210 ms/utterance) |
| CPU | AMD EPYC 7763, 64 cores |
| RAM | 512 GB DDR4 |

Minimum to reproduce evaluation: 1 × GPU with ≥ 24 GB VRAM (RTX 3090 / A100).  
CPU-only mode is supported but inference will be slow (~4–6 s/utterance).

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/your-org/AraEmoGPT-reproducibility.git
cd AraEmoGPT-reproducibility
conda env create -f environment.yml
conda activate araemogpt

# 2. Download datasets (see data/download_scripts/)
bash data/download_scripts/get_iemocap.sh
bash data/download_scripts/get_meld.sh
bash data/download_scripts/get_arpanemo.sh
bash data/download_scripts/get_ksuemotions.sh
bash data/download_scripts/get_kedas.sh

# 3. Synthesize ArPanEmo audio
python data/preprocessing/tts_synthesis_arpanemo.py \
    --arpanemo_root data/raw/arpanemo

# 4. Build knowledge base
python knowledge_base/build_kb_index.py \
    --arpanemo_root data/raw/arpanemo \
    --ksuemotions_root data/raw/ksuemotions \
    --kedas_root data/raw/kedas \
    --output_dir knowledge_base/

# 5. Validate KB retrieval (expected: 84.2% top-5 precision)
python knowledge_base/validate_retrieval.py \
    --kb_index knowledge_base/faiss_index \
    --arpanemo_root data/raw/arpanemo

# 6. Train (all datasets)
python training/train.py --config config/araemogpt_main.yaml --dataset iemocap
python training/train.py --config config/araemogpt_main.yaml --dataset meld
python training/train.py --config config/araemogpt_main.yaml --dataset arpanemo

# 7. Reproduce all tables and figures
bash figures/generate_all_figures.sh
```

Full step-by-step instructions: `docs/REPRODUCING_RESULTS.md`

---

## Repository structure

```
AraEmoGPT-reproducibility/
├── README.md
├── LICENSE
├── environment.yml
├── requirements.txt
├── config/
│   ├── araemogpt_main.yaml        # backbone + LoRA r=16
│   ├── cmgaf_config.yaml
│   ├── hcet_config.yaml
│   ├── raci_config.yaml
│   └── lora_sweep_config.yaml     # r ∈ {8,16,32,64}
├── data/
│   ├── raw/                       # download via scripts (not redistributed)
│   ├── download_scripts/
│   ├── ontology_mapping/
│   └── preprocessing/
├── knowledge_base/
├── src/                           # model source code
├── training/
├── evaluation/                    # one script per table/figure
├── figures/
├── results/
├── notebooks/
└── docs/
```

---

## Changelog — fixes applied in this revision

This revision fixes bugs that would have **prevented the package from
running at all**, plus the remaining completeness gaps identified in
review:

1. **Critical — package/module name collision (now fixed).** `src/model.py`
   and the `src/model/` package (holding `ablation_variants.py`) coexisted
   with the same import path. Python silently resolved `src.model` to the
   *package*, whose `__init__.py` was empty — so `from src.model import
   AraEmoGPT`, used in every training and evaluation script, failed with
   `ImportError: cannot import name 'AraEmoGPT'`. Fixed by merging: the
   model class now lives in `src/model/araemogpt.py` and is re-exported
   from `src/model/__init__.py`.
2. **Critical — syntax errors in all three dataset classes (now fixed.)**
   `src/data/{iemocap,meld,arpanemo}_dataset.py` each contained
   `class (Dataset):` — a missing class name, which is a hard
   `SyntaxError` that broke every file importing them. Renamed to
   `IEMOCAPDataset`, `MELDDataset`, `ArPanEmoDataset` respectively.
3. **`evaluation/eval_iemocap.py` restored.** Present in an earlier version
   of this package, dropped during the last rebuild, now re-added —
   reproduces Table VI, the per-class F1 values behind Figure 9, and the
   confusion-matrix data behind Figure 5's IEMOCAP panel.
4. **`figures/generate_fig2_architecture.py` added.** Previously the only
   figure with no regeneration script, despite being the most-revised
   figure. Renders all five panels with the correct CMGAF / RACI /
   HCET labels at a verified ≥300 dpi (prints and checks its own output
   metadata to catch future DPI regressions automatically).
5. **Knowledge-base artifacts — claim corrected.** A previous version of
   the accompanying report claimed `kb_exemplars.jsonl` and `faiss_index/`
   were included; they were not. See `knowledge_base/README.md` — these
   are build outputs derived from licensed corpora and are regenerated
   locally via `build_kb_index.py`, not committed.
6. **Two garbage directories removed.** The previous zip contained
   `{config,data/{raw/{...}` and `{notebooks,docs,figures,results` — leftover
   from a shell brace-expansion that wasn't evaluated (likely run under
   `sh` instead of `bash`) during a prior packaging step.

All `.py` files in this package now pass `ast.parse` (syntax-valid), and
the `AraEmoGPT` import chain was verified to resolve correctly (checked
with dependency stubs, since this environment doesn't have `torch`/
`transformers` installed) — confirm with `pip install -r requirements.txt`
and `python -c "from src.model import AraEmoGPT"` after cloning.
