"""
data/preprocessing/tts_synthesis_arpanemo.py
Synthesizes Arabic TTS audio for ArPanEmo text-only posts.

ArPanEmo is a text-only dataset (11,128 tweets). This script uses
a publicly available Arabic TTS system to generate audio files
for multimodal evaluation. As noted in paper Section VI:
"This study uses synthetic Arabic TTS-generated audio for ArPanEmo,
as there is no large-scale naturally-recorded Arabic multimodal
emotion corpus available."

TTS engine: Facebook MMS-TTS Arabic (facebook/mms-tts-ara)
Output format: 16 kHz mono WAV, 16-bit PCM

Usage:
    python data/preprocessing/tts_synthesis_arpanemo.py \
        --arpanemo_root data/raw/arpanemo \
        --output_dir data/raw/arpanemo/audio \
        --split all
"""

import os
import argparse
import json
import csv
import torch
import soundfile as sf
from tqdm import tqdm
from transformers import VitsModel, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arpanemo_root", type=str, required=True)
    p.add_argument("--output_dir",    type=str, default=None)
    p.add_argument(
        "--split",
        type=str,
        default="all",
        choices=["train", "val", "test", "all"],
        help="Which split to synthesize. 'all' processes all splits.",
    )
    p.add_argument(
        "--tts_model",
        type=str,
        default="facebook/mms-tts-ara",
        help="HuggingFace TTS model ID",
    )
    p.add_argument("--sample_rate", type=int, default=16000)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_arpanemo_split(root: str, split: str) -> list:
    """Load ArPanEmo text entries for a given split."""
    split_file = os.path.join(root, f"{split}.csv")
    entries = []
    with open(split_file, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append({
                "id":    row["id"],
                "text":  row["text"],
                "label": row["emotion"],
            })
    return entries


def synthesize(
    entries:    list,
    model,
    tokenizer,
    output_dir: str,
    device:     torch.device,
    sample_rate:int,
) -> list:
    """
    Synthesizes audio for each entry and saves as WAV.
    Returns list of dicts with audio paths added.
    """
    os.makedirs(output_dir, exist_ok=True)
    results = []
    for entry in tqdm(entries, desc="Synthesizing"):
        audio_path = os.path.join(output_dir, f"{entry['id']}.wav")
        if os.path.exists(audio_path):
            results.append({**entry, "audio_path": audio_path})
            continue

        inputs = tokenizer(entry["text"], return_tensors="pt").to(device)
        with torch.no_grad():
            output = model(**inputs).waveform    # (1, T)
        waveform = output.squeeze().cpu().numpy()

        sf.write(audio_path, waveform, sample_rate)
        results.append({**entry, "audio_path": audio_path})

    return results


def main():
    args   = parse_args()
    device = torch.device(args.device)
    output_dir = args.output_dir or os.path.join(args.arpanemo_root, "audio")

    print(f"Loading TTS model: {args.tts_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.tts_model)
    model     = VitsModel.from_pretrained(args.tts_model).to(device)
    model.eval()

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        print(f"\nSynthesizing split: {split}")
        entries = load_arpanemo_split(args.arpanemo_root, split)
        print(f"  {len(entries)} entries")
        split_out = os.path.join(output_dir, split)
        results   = synthesize(entries, model, tokenizer, split_out,
                               device, args.sample_rate)

        manifest = os.path.join(args.arpanemo_root, f"{split}_with_audio.jsonl")
        with open(manifest, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  Manifest saved: {manifest}")

    print("\nTTS synthesis complete.")
    print("NOTE: Synthesized audio reflects TTS acoustic conditions, not natural")
    print("Arabic speech. See paper Section VI for evaluation scope.")


if __name__ == "__main__":
    main()
