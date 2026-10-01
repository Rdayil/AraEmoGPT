"""
knowledge_base/validate_retrieval.py
Validates RACI KB retrieval precision (paper Section V).

Expected: 84.2% top-5 precision on 500-utterance ArPanEmo validation set.
"Correct" = retrieved exemplar's emotion class matches query's ground-truth class.

Usage:
    python knowledge_base/validate_retrieval.py \
        --kb_index    knowledge_base/faiss_index \
        --kb_exemplars knowledge_base/kb_exemplars.jsonl \
        --arpanemo_root data/raw/arpanemo \
        --n_val       500
"""

import os
import json
import argparse
import numpy as np
import torch
import faiss
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--kb_index",     type=str,
                   default="knowledge_base/faiss_index")
    p.add_argument("--kb_exemplars", type=str,
                   default="knowledge_base/kb_exemplars.jsonl")
    p.add_argument("--arpanemo_root",type=str, default="data/raw/arpanemo")
    p.add_argument("--n_val",        type=int, default=500)
    p.add_argument("--top_r",        type=int, default=5)
    p.add_argument("--model_name",   type=str,
                   default="aubmindlab/bert-large-arabertv02")
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args   = parse_args()
    device = args.device

    print("Loading FAISS index...")
    index = faiss.read_index(
        os.path.join(args.kb_index, "araemogpt_kb.faiss")
    )
    print(f"  Index size: {index.ntotal} exemplars")

    print("Loading KB metadata...")
    kb_meta = []
    with open(args.kb_exemplars, encoding="utf-8") as f:
        for line in f:
            kb_meta.append(json.loads(line))
    kb_emotions = [e["emotion"] for e in kb_meta]

    print("Loading AraBERT encoder...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model     = AutoModel.from_pretrained(args.model_name).to(device).eval()

    print(f"Loading {args.n_val} ArPanEmo validation utterances...")
    val_entries = []
    val_file    = os.path.join(args.arpanemo_root, "val.jsonl")
    with open(val_file, encoding="utf-8") as f:
        for line in f:
            val_entries.append(json.loads(line))
            if len(val_entries) >= args.n_val:
                break
    print(f"  Loaded {len(val_entries)} validation utterances")

    val_texts   = [e["text"]    for e in val_entries]
    val_labels  = [e["emotion"] for e in val_entries]

    print("Encoding validation utterances...")
    val_embs = encode_texts(val_texts, tokenizer, model, device)

    print(f"Computing top-{args.top_r} retrieval precision...")
    correct = 0
    for i, (emb, true_label) in enumerate(
        tqdm(zip(val_embs, val_labels), total=len(val_labels))
    ):
        _, I = index.search(emb.reshape(1, -1), args.top_r)
        retrieved_emotions = [kb_emotions[idx] for idx in I[0] if idx >= 0]
        if true_label in retrieved_emotions:
            correct += 1

    precision = correct / len(val_labels) * 100.0
    print(f"\n{'='*50}")
    print(f"Top-{args.top_r} retrieval precision: {precision:.2f}%")
    print(f"Expected (paper Section V):           84.20%")
    print(f"{'='*50}")

    if abs(precision - 84.2) < 2.0:
        print("✓ Retrieval precision within tolerance of paper value.")
    else:
        print("⚠ Retrieval precision differs from paper by >2%. "
              "Check KB construction pipeline.")


if __name__ == "__main__":
    main()
