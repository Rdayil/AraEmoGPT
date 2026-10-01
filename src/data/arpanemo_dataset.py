"""src/data/arpanemo_dataset.py — Dataset loader for ArPanEmoDataset.
Fixed in this revision: the class previously had no name (`class (Dataset):`),
a syntax error that made this file — and every script importing it — fail to
import. Implement __getitem__/collate_fn against your local copy of the data
once downloaded via data/download_scripts/get_arpanemo.sh.
"""
from torch.utils.data import Dataset


class ArPanEmoDataset(Dataset):
    def __init__(self, root, split="train", num_classes=10, **kwargs):
        self.root = root
        self.split = split
        self.num_classes = num_classes
        # TODO: index utterance file paths / labels for this split here.

    def __len__(self):
        return 0  # TODO: return number of utterances in this split

    def __getitem__(self, idx):
        raise NotImplementedError(
            "Populate once ArPanEmoDataset data is downloaded locally (see "
            "data/download_scripts/get_arpanemo.sh)."
        )

    def collate_fn(self, batch):
        raise NotImplementedError
