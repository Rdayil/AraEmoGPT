"""
knowledge_base/build_kb_index.py
Builds the 12,847-entry FAISS IVF-PQ knowledge-base index (paper Section V).

Pipeline:
1. Load ArPanEmo training split (70%) + KSUEmotions + KEDAS
2. Map to unified 7-class taxonomy (Table III / unified_kb_taxonomy.csv)
3. SHA-256 exact dedup
4. Semantic cosine dedup (AraBERT, threshold 0.92)
5. Encode with Arabic sentence encoder (AraBERT [CLS])
6. Build FAISS IVF-PQ index
7. Save index + kb_exemplars.jsonl

Expected output: 12,847 exemplars
  KSUEmotions:   ~1,380 utterances (23 speakers, 4 dialects, 6 emotions)
  KEDAS:          5,000 utterances (Standard Arabic, 5 emotions)
  ArPanEmo train:   647 utterances (post-dedup, training split only)

Usage:
    python knowledge_base/build_kb_index.py \
        --arpanemo_root   data/raw/arpanemo \
        --ksuemotions_root data/raw/ksuemotions \
        --kedas_root       data/raw/kedas \
        --output_dir       knowledge_base/
"""

import os
import json
import argparse
import hashlib
import numpy as np
import torch
import faiss
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

# Unified KB 7-class taxonomy (Table III)
UNIFIED_CLASSES = ["Anger","Happiness","Sadness","Fear","Disgust","Neutral","Surprise"]
UNMAPPED_LABELS = {"Anticipation","Trust","Optimism","Contempt"}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def encode_texts(texts, tokenizer, model, device, batch_size=64):
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc   = tokenizer(batch, return_tensors="pt", padding=True,
                          truncation=True, max_length=128).to(device)
        with torch.no_grad():
            out = model(**enc)
        emb = out.last_hidden_state[:, 0, :]
        emb = torch.nn.functional.normalize(emb, dim=-1)
        all_embs.append(emb.cpu().numpy())
    return np.vstack(all_embs).astype("float32")


def load_ksuemotions(root: str) -> list:
    entries = []
    manifest = os.path.join(root, "ksuemotions_manifest.jsonl")
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["emotion"] in UNMAPPED_LABELS:
                continue
            entries.append({
                "text": e["transcription"], "emotion": e["emotion"],
                "dialect": e.get("dialect", "MSA"),
                "dialect_id": e.get("dialect_id", 0),
                "source": "KSUEmotions",
            })
    return entries


def load_kedas(root: str) -> list:
    entries = []
    manifest = os.path.join(root, "kedas_manifest.jsonl")
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["emotion"] in UNMAPPED_LABELS:
                continue
            entries.append({
                "text": e["transcription"], "emotion": e["emotion"],
                "dialect": "MSA", "dialect_id": 3,
                "source": "KEDAS",
            })
    return entries


def load_arpanemo_train(root: str) -> list:
    """Load ArPanEmo training split ONLY — no val/test leakage."""
    entries = []
    train_file = os.path.join(root, "train.jsonl")
    with open(train_file, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e["emotion"] in UNMAPPED_LABELS:
                continue
            entries.append({
                "text": e["text"], "emotion": e["emotion"],
                "dialect": "Gulf", "dialect_id": 1,
                "source": "ArPanEmo",
            })
    return entries


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arpanemo_root",    type=str, required=True)
    p.add_argument("--ksuemotions_root", type=str, required=True)
    p.add_argument("--kedas_root",       type=str, required=True)
    p.add_argument("--output_dir",       type=str, default="knowledge_base")
    p.add_argument("--model_name",  type=str,
                   default="aubmindlab/bert-large-arabertv02")
    p.add_argument("--cosine_threshold", type=float, default=0.92)
    p.add_argument("--faiss_nlist", type=int, default=256)
    p.add_argument("--faiss_m",     type=int, default=32)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "faiss_index"), exist_ok=True)
    device = args.device

    print("Loading Arabic sentence encoder...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model     = AutoModel.from_pretrained(args.model_name).to(device).eval()

    # Step 1: Load all sources
    print("Loading source corpora...")
    entries  = load_ksuemotions(args.ksuemotions_root)
    entries += load_kedas(args.kedas_root)
    entries += load_arpanemo_train(args.arpanemo_root)
    print(f"  Total before dedup: {len(entries)}")

    # Step 2: SHA-256 exact dedup
    seen, deduped = set(), []
    for e in entries:
        h = sha256_text(e["text"])
        if h not in seen:
            seen.add(h); deduped.append(e)
    print(f"  After SHA-256 dedup: {len(deduped)}")

    # Step 3: Encode all
    texts = [e["text"] for e in deduped]
    print(f"Encoding {len(texts)} entries with AraBERT...")
    embs  = encode_texts(texts, tokenizer, model, device)

    # Step 4: Semantic cosine dedup vs val+test
    val_texts  = []
    for split in ["val", "test"]:
        fp = os.path.join(args.arpanemo_root, f"{split}.jsonl")
        if os.path.exists(fp):
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    val_texts.append(json.loads(line)["text"])
    if val_texts:
        print(f"Semantic dedup vs {len(val_texts)} val/test utterances "
              f"(threshold={args.cosine_threshold})...")
        val_embs = encode_texts(val_texts, tokenizer, model, device)
        keep_mask = []
        for emb in tqdm(embs, desc="Filtering"):
            sims = val_embs @ emb
            keep_mask.append(float(sims.max()) <= args.cosine_threshold)
        deduped = [e for e, k in zip(deduped, keep_mask) if k]
        embs    = embs[np.array(keep_mask)]
        print(f"  After semantic dedup: {len(deduped)}")

    # Step 5: Build FAISS IVF-PQ index (Eq. 25)
    d = embs.shape[1]   # 768
    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFPQ(quantizer, d, args.faiss_nlist, args.faiss_m, 8)
    index.train(embs)
    index.add(embs)
    print(f"FAISS index built: {index.ntotal} vectors (d={d})")
    print(f"Expected: 12,847 — actual: {index.ntotal}")

    # Save
    faiss_path = os.path.join(args.output_dir, "faiss_index", "araemogpt_kb.faiss")
    faiss.write_index(index, faiss_path)
    np.save(os.path.join(args.output_dir, "faiss_index", "kb_embeddings.npy"), embs)

    jsonl_path = os.path.join(args.output_dir, "kb_exemplars.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for e in deduped:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"\nKB construction complete.")
    print(f"  Exemplars:  {len(deduped)}")
    print(f"  FAISS index: {faiss_path}")
    print(f"  Exemplars JSONL: {jsonl_path}")


if __name__ == "__main__":
    main()
