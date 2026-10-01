"""
data/preprocessing/dedup_semantic_cosine.py
Semantic cosine deduplication — Step 2 of KB construction (paper Section V).

Removes any KB candidate whose AraBERT embedding cosine similarity to
any validation or test utterance exceeds 0.92, preventing evaluation leakage.
Threshold: 0.92 (paper Section V, Abstract).

Applied after SHA-256 exact dedup; before FAISS indexing.

Usage:
    python data/preprocessing/dedup_semantic_cosine.py \
        --kb_jsonl     knowledge_base/kb_sha256_dedup.jsonl \
        --val_test_jsonl data/raw/arpanemo/val_with_audio.jsonl \
                         data/raw/arpanemo/test_with_audio.jsonl \
        --output_jsonl knowledge_base/kb_semantic_dedup.jsonl \
        --threshold    0.92
"""

import json
import argparse
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--kb_jsonl",       type=str, required=True)
    p.add_argument("--val_test_jsonl", type=str, nargs="+", required=True)
    p.add_argument("--output_jsonl",   type=str, required=True)
    p.add_argument("--threshold",      type=float, default=0.92)
    p.add_argument("--model_name",     type=str,
                   default="aubmindlab/bert-large-arabertv02")
    p.add_argument("--batch_size",     type=int, default=64)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def encode_texts(texts: list, tokenizer, model, device: str,
                 batch_size: int) -> np.ndarray:
    """Encode texts using AraBERT [CLS] embeddings."""
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc   = tokenizer(batch, return_tensors="pt", padding=True,
                          truncation=True, max_length=128).to(device)
        with torch.no_grad():
            out = model(**enc)
        cls_emb = out.last_hidden_state[:, 0, :]    # (B, 768)
        cls_emb = torch.nn.functional.normalize(cls_emb, dim=-1)
        all_embs.append(cls_emb.cpu().numpy())
    return np.vstack(all_embs)


def main():
    args   = parse_args()
    device = args.device

    print(f"Loading AraBERT: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model     = AutoModel.from_pretrained(args.model_name).to(device).eval()

    # Load validation/test texts (to avoid leakage)
    val_test_texts = []
    for path in args.val_test_jsonl:
        with open(path, encoding="utf-8") as f:
            for line in f:
                val_test_texts.append(json.loads(line)["text"])
    print(f"Encoding {len(val_test_texts)} val/test utterances...")
    val_test_embs = encode_texts(val_test_texts, tokenizer, model, device,
                                 args.batch_size)  # (N_vt, 768)

    # Load KB candidates
    kb_entries = []
    with open(args.kb_jsonl, encoding="utf-8") as f:
        for line in f:
            kb_entries.append(json.loads(line))
    kb_texts = [e["text"] for e in kb_entries]
    print(f"Encoding {len(kb_texts)} KB candidates...")
    kb_embs = encode_texts(kb_texts, tokenizer, model, device, args.batch_size)

    # Filter: remove KB entry if max cosine sim to any val/test > threshold
    kept, removed = 0, 0
    with open(args.output_jsonl, "w", encoding="utf-8") as fout:
        for i, (entry, emb) in enumerate(tqdm(zip(kb_entries, kb_embs),
                                              total=len(kb_entries),
                                              desc="Filtering")):
            sims = val_test_embs @ emb   # (N_vt,) — embs already L2-normalized
            if sims.max() > args.threshold:
                removed += 1
                continue
            entry["embedding"] = emb.tolist()
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Semantic dedup (threshold={args.threshold}): "
          f"{kept} kept, {removed} removed")
    print(f"Output: {args.output_jsonl}")


if __name__ == "__main__":
    main()
