"""
eval_cross_dataset_transfer.py
Reproduces Table XI: Cross-Dataset Transfer Analysis
Weighted Accuracy (%) under Shared Five-Class Ontology

Transfer conditions (Table XI):
  IEMOCAP → MELD    AraEmoGPT=54.17, Emotion-LLaMA=49.83, InstructERC=49.21
  MELD → IEMOCAP    AraEmoGPT=57.34, Emotion-LLaMA=52.91, InstructERC=51.63
  IEMOCAP → ArPanEmo AraEmoGPT=45.28, Emotion-LLaMA=38.74, InstructERC=37.86
  ArPanEmo → IEMOCAP AraEmoGPT=50.12, Emotion-LLaMA=43.67, InstructERC=42.49

Shared 5-class ontology (Table X):
  Anger, Happiness, Sadness, Fear, Neutral
  Unmapped classes (Disgust, Surprise, Contempt, Anticipation, Trust, Optimism)
  are EXCLUDED from all transfer experiments.

Protocol (Section VI):
  Output head reduced to 5 neurons; softmax re-trained from scratch on
  5-class target split before evaluation on 5-class test set.
  Chance baseline = 20.0% (uniform prior over 5 classes).
"""

import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score

from src.model import AraEmoGPT
from src.data.iemocap_dataset  import IEMOCAPDataset
from src.data.meld_dataset      import MELDDataset
from src.data.arpanemo_dataset  import ArPanEmoDataset
from src.utils.metrics          import weighted_accuracy


# ── 5-class shared ontology ───────────────────────────────────────────────────
SHARED_CLASSES = ["anger", "happiness", "sadness", "fear", "neutral"]
NUM_SHARED     = 5
SEED           = 42

# Per-dataset label → shared ontology index (-1 = unmapped, excluded)
LABEL_MAP = {
    "IEMOCAP": {
        "angry":   0,   # → Anger
        "happy":   1,   # → Happiness (includes "excited")
        "sad":     2,   # → Sadness
        "neutral": 4,   # → Neutral
        # no Fear in IEMOCAP → evaluated only where available
    },
    "MELD": {
        "anger":   0,
        "joy":     1,
        "sadness": 2,
        "fear":    3,
        "neutral": 4,
        "disgust": -1,  # unmapped
        "surprise":-1,  # unmapped
    },
    "ArPanEmo": {
        "anger":       0,
        "happiness":   1,
        "sadness":     2,
        "fear":        3,
        # no Neutral in ArPanEmo → excluded
        "disgust":    -1,
        "surprise":   -1,
        "anticipation":-1,
        "trust":      -1,
        "optimism":   -1,
        "contempt":   -1,
    },
}

# Majority-class baselines for the mapped subsets (from paper Table XI)
MAJORITY_BASELINE = {
    "IEMOCAP":  29.8,
    "MELD":     46.8,
    "ArPanEmo": 27.3,
}

# Paper Table XI reference values
PAPER_TABLE_XI = {
    "IEMOCAP→MELD":     {"AraEmoGPT": 54.17, "Emotion-LLaMA": 49.83, "InstructERC": 49.21},
    "MELD→IEMOCAP":     {"AraEmoGPT": 57.34, "Emotion-LLaMA": 52.91, "InstructERC": 51.63},
    "IEMOCAP→ArPanEmo": {"AraEmoGPT": 45.28, "Emotion-LLaMA": 38.74, "InstructERC": 37.86},
    "ArPanEmo→IEMOCAP": {"AraEmoGPT": 50.12, "Emotion-LLaMA": 43.67, "InstructERC": 42.49},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cross-dataset transfer analysis — Table XI"
    )
    p.add_argument("--config",        type=str, default="config/araemogpt_main.yaml")
    p.add_argument("--iemocap_root",  type=str, default="data/raw/iemocap")
    p.add_argument("--meld_root",     type=str, default="data/raw/meld")
    p.add_argument("--arpanemo_root", type=str, default="data/raw/arpanemo")
    p.add_argument(
        "--checkpoints_dir",
        type=str,
        default="checkpoints",
        help="Directory containing araemogpt_iemocap_best.pt etc.",
    )
    p.add_argument(
        "--finetune_epochs",
        type=int,
        default=5,
        help="Epochs for softmax head fine-tuning on target train split",
    )
    p.add_argument("--batch_size",  type=int, default=16)
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--output_dir",  type=str, default="results/tables")
    return p.parse_args()


def remap_labels(labels: np.ndarray, label_map: dict,
                 original_classes: list) -> tuple:
    """
    Re-index labels using shared ontology. Returns (new_labels, valid_mask).
    Utterances with unmapped classes (value=-1) are excluded.
    """
    new_labels = np.array([
        label_map.get(original_classes[l], -1) for l in labels
    ])
    valid_mask = new_labels >= 0
    return new_labels[valid_mask], valid_mask


def replace_head(model: AraEmoGPT, num_classes: int) -> AraEmoGPT:
    """Replace the classification head with a fresh num_classes-output head."""
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    nn.init.xavier_uniform_(model.classifier.weight)
    nn.init.zeros_(model.classifier.bias)
    return model


def finetune_head(
    model:       AraEmoGPT,
    train_loader:DataLoader,
    device:      torch.device,
    epochs:      int,
    label_map:   dict,
    orig_classes:list,
) -> AraEmoGPT:
    """Fine-tune only the classification head on the target training split."""
    # Freeze all parameters except the classifier head
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("classifier")

    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=2e-4)
    criterion = nn.CrossEntropyLoss()
    model.train()

    for epoch in range(epochs):
        total_loss, n = 0.0, 0
        for batch in train_loader:
            raw_labels = batch["labels"].numpy()
            new_labels, valid = remap_labels(raw_labels, label_map, orig_classes)
            if valid.sum() == 0:
                continue

            logits = model(
                audio_feats=batch["audio"][valid].to(device),
                text_ids=batch["text_ids"][valid].to(device),
                text_mask=batch["text_mask"][valid].to(device),
                speaker_ids=batch["speaker_ids"][valid].to(device),
                utt_indices=batch["utt_indices"][valid].to(device),
            )
            loss = criterion(logits, torch.tensor(new_labels).to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * valid.sum()
            n += valid.sum()

        if n > 0:
            print(f"    Epoch {epoch+1}/{epochs}  loss={total_loss/n:.4f}")

    return model


@torch.no_grad()
def evaluate_transfer(
    model:       AraEmoGPT,
    test_loader: DataLoader,
    device:      torch.device,
    label_map:   dict,
    orig_classes:list,
) -> float:
    model.eval()
    all_preds, all_labels = [], []
    for batch in test_loader:
        raw_labels = batch["labels"].numpy()
        new_labels, valid = remap_labels(raw_labels, label_map, orig_classes)
        if valid.sum() == 0:
            continue

        logits = model(
            audio_feats=batch["audio"][valid].to(device),
            text_ids=batch["text_ids"][valid].to(device),
            text_mask=batch["text_mask"][valid].to(device),
            speaker_ids=batch["speaker_ids"][valid].to(device),
            utt_indices=batch["utt_indices"][valid].to(device),
        )
        preds = logits.argmax(-1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(new_labels.tolist())

    return weighted_accuracy(np.array(all_labels), np.array(all_preds), NUM_SHARED)


def get_loaders(name: str, roots: dict, batch_size: int,
                num_classes: int) -> tuple:
    """Returns (train_loader, test_loader, original_class_list)."""
    if name == "IEMOCAP":
        train_ds = IEMOCAPDataset(roots["iemocap"], test_session=5,
                                  split="train", num_classes=num_classes)
        test_ds  = IEMOCAPDataset(roots["iemocap"], test_session=5,
                                  split="test",  num_classes=num_classes)
        orig_cls = ["angry", "happy", "sad", "neutral"]
    elif name == "MELD":
        train_ds = MELDDataset(roots["meld"], split="train", num_classes=num_classes)
        test_ds  = MELDDataset(roots["meld"], split="test",  num_classes=num_classes)
        orig_cls = ["anger","disgust","fear","joy","neutral","sadness","surprise"]
    else:  # ArPanEmo
        train_ds = ArPanEmoDataset(roots["arpanemo"], split="train",
                                   num_classes=num_classes, tts_audio=True)
        test_ds  = ArPanEmoDataset(roots["arpanemo"], split="test",
                                   num_classes=num_classes, tts_audio=True)
        orig_cls = ["anger","happiness","sadness","fear","disgust","neutral",
                    "surprise","anticipation","trust","optimism"]

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, collate_fn=train_ds.collate_fn)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=2, collate_fn=test_ds.collate_fn)
    return train_loader, test_loader, orig_cls


DATASET_NUM_CLASSES = {"IEMOCAP": 4, "MELD": 7, "ArPanEmo": 10}
DATASET_CKPT = {
    "IEMOCAP":  "araemogpt_iemocap_best.pt",
    "MELD":     "araemogpt_meld_best.pt",
    "ArPanEmo": "araemogpt_arpanemo_best.pt",
}
TRANSFER_CONDITIONS = [
    ("IEMOCAP",   "MELD"),
    ("MELD",      "IEMOCAP"),
    ("IEMOCAP",   "ArPanEmo"),
    ("ArPanEmo",  "IEMOCAP"),
]


def main() -> None:
    args   = parse_args()
    device = torch.device(args.device)
    set_seed(SEED)
    roots  = {
        "iemocap":  args.iemocap_root,
        "meld":     args.meld_root,
        "arpanemo": args.arpanemo_root,
    }

    print("=" * 65)
    print("AraEmoGPT — Cross-Dataset Transfer Analysis (Table XI)")
    print("Shared 5-class ontology: Anger, Happiness, Sadness, Fear, Neutral")
    print("Chance baseline = 20.0%")
    print("=" * 65)

    results = {}

    for src, tgt in TRANSFER_CONDITIONS:
        condition = f"{src}→{tgt}"
        print(f"\n--- {condition} ---")

        ckpt_path = os.path.join(args.checkpoints_dir, DATASET_CKPT[src])
        if not os.path.exists(ckpt_path):
            print(f"  [SKIP] Source checkpoint not found: {ckpt_path}")
            continue

        # Load source-trained model
        model = AraEmoGPT.from_pretrained(
            config_path=args.config,
            checkpoint_path=ckpt_path,
            num_classes=DATASET_NUM_CLASSES[src],
        )
        # Replace head for 5-class target
        model = replace_head(model, NUM_SHARED)
        model.to(device)

        # Get target train/test loaders
        tgt_num_cls = DATASET_NUM_CLASSES[tgt]
        train_loader, test_loader, orig_classes = get_loaders(
            tgt, roots, args.batch_size, tgt_num_cls
        )

        # Fine-tune head on target train split
        print(f"  Fine-tuning head on {tgt} training set ({args.finetune_epochs} epochs)...")
        target_label_map = LABEL_MAP[tgt]
        model = finetune_head(
            model, train_loader, device,
            args.finetune_epochs, target_label_map, orig_classes,
        )

        # Evaluate on target test split
        wa = evaluate_transfer(model, test_loader, device, target_label_map, orig_classes)
        paper_wa  = PAPER_TABLE_XI[condition]["AraEmoGPT"]
        majority  = MAJORITY_BASELINE[tgt]
        results[condition] = wa

        print(f"  WA = {wa:.2f}%  (paper: {paper_wa:.2f}%)")
        print(f"  Chance baseline = 20.0%  Majority baseline = {majority:.1f}%")
        del model

    # ── Table XI summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("Table XI — Cross-Dataset Transfer Results")
    print("=" * 65)
    print(f"{'Train → Test':<22} {'Our WA':>8} {'Paper WA':>9} {'Chance':>7} {'Majority':>9}")
    print("-" * 65)
    for condition, wa in results.items():
        src, tgt = condition.split("→")
        paper_wa  = PAPER_TABLE_XI[condition]["AraEmoGPT"]
        majority  = MAJORITY_BASELINE[tgt]
        print(
            f"{condition:<22} {wa:>8.2f}%  {paper_wa:>8.2f}%  "
            f"{'20.0%':>7}  {majority:>8.1f}%"
        )

    # Save CSV
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "table_XI_cross_dataset_transfer.csv")
    with open(out_path, "w") as f:
        f.write("Condition,AraEmoGPT WA (%),Chance Baseline (%),Majority Baseline (%)\n")
        for cond, wa in results.items():
            tgt = cond.split("→")[1]
            f.write(f"{cond},{wa:.2f},20.0,{MAJORITY_BASELINE[tgt]:.1f}\n")
    print(f"\nTable XI saved to: {out_path}")


if __name__ == "__main__":
    main()
