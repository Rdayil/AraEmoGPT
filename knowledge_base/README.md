# Knowledge-base artifacts

A previous version of this package's accompanying rebuttal claimed that
`kb_exemplars.jsonl` and a serialized `faiss_index/` directory were included
here. That was incorrect — only the two *generator* scripts were ever
present:

- `build_kb_index.py` — builds the 12,847-entry index from
  ArPanEmo(train)+KSUEmotions+KEDAS (dedup -> encode -> FAISS IVF-PQ).
- `validate_retrieval.py` — reproduces the 84.2% top-5 retrieval precision
  reported in Section VI.

`kb_exemplars.jsonl` and `faiss_index/` are **build outputs**, not source
files: they are derived from licensed datasets (IEMOCAP/MELD-style access
agreements apply to KSUEmotions/KEDAS as well — see
`../docs/DATASET_LICENSES.md`), so they are regenerated locally rather than
committed to the repository, consistent with how the per-dataset
`data/download_scripts/get_*.sh` scripts are instructional rather than
auto-fetching gated data.

To regenerate them after downloading the three source corpora:

```bash
python build_kb_index.py \
    --arpanemo_root data/raw/arpanemo \
    --ksuemotions_root data/raw/ksuemotions \
    --kedas_root data/raw/kedas \
    --output_dir knowledge_base/
# -> writes knowledge_base/kb_exemplars.jsonl
# -> writes knowledge_base/faiss_index/araemogpt_kb.faiss (+ kb_embeddings.npy)

python validate_retrieval.py --kb_dir knowledge_base/
# -> reports top-5 retrieval precision on the 500-utterance held-out set
```

This directory intentionally does not ship a fabricated or placeholder
`kb_exemplars.jsonl`, since any such file would misrepresent what the
build pipeline actually produces from the real corpora.
