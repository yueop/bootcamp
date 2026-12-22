from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from datasets import CamusDataset as FrameDataset, augment_pair


def load_tensors(split):
    root = Path(__file__).resolve().parent / "data/CAMUS_public"
    if not (root / "database_nifti").is_dir():
        root = Path.cwd()
    frames = FrameDataset(root, split, partition="team")
    images, masks = zip(*frames)
    return torch.stack(images), torch.stack(masks).unsqueeze(1)


class CamusDataset(Dataset):
    def __init__(self, X, Y, augment=False):
        self.X = X                  # (N, 1, 256, 256), 0~1 float
        self.Y = Y                  # (N, 1, 256, 256), 0/1 long
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]             # (1, 256, 256)
        y = self.Y[idx]

        if self.augment:
            return augment_pair(x, y)
        return x, y


X_train, Y_train = load_tensors("training")
X_val, Y_val = load_tensors("validation")
X_test, Y_test = load_tensors("testing")

train_dataset = train_ds = CamusDataset(X_train, Y_train, augment=True)
val_dataset = val_ds = CamusDataset(X_val, Y_val)
test_dataset = test_ds = CamusDataset(X_test, Y_test)

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)
