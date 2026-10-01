"""
data/preprocessing/dedup_sha256.py
SHA-256 exact deduplication — Step 1 of KB construction (paper Section V).

Hashes each utterance transcription; removes exact duplicates.
Applied before semantic deduplication (dedup_semantic_cosine.py).

Usage:
    python data/preprocessing/dedup_sha256.py \
        --input_jsonl knowledge_base/kb_raw.jsonl \
        --output_jsonl knowledge_base/kb_sha256_dedup.jsonl
"""

import hashlib
import json
import argparse


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_jsonl",  type=str, required=True)
    p.add_argument("--output_jsonl", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    seen_hashes = set()
    kept, removed = 0, 0

    with open(args.input_jsonl, encoding="utf-8") as fin, \
         open(args.output_jsonl, "w", encoding="utf-8") as fout:
        for line in fin:
            entry = json.loads(line)
            h = sha256_text(entry["text"])
            if h in seen_hashes:
                removed += 1
                continue
            seen_hashes.add(h)
            fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            kept += 1

    print(f"SHA-256 dedup: {kept} kept, {removed} removed")
    print(f"Output: {args.output_jsonl}")


if __name__ == "__main__":
    main()
