"""Load BloodMNIST with its official train/val/test split."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from .preprocessing import CLASS_NAMES, preprocess

DATA_DIR = Path("data")


def load_split(split: str, size: int = 64, synthetic: bool = False):
    """Return (images uint8 [N, H, W, 3], labels int64 [N]) for train, val or test."""
    if synthetic:
        return _synthetic_split(split, size)
    from medmnist import BloodMNIST

    DATA_DIR.mkdir(exist_ok=True)
    ds = BloodMNIST(split=split, size=size, root=str(DATA_DIR), download=True)
    return ds.imgs, ds.labels.squeeze(1).astype(np.int64)


def _synthetic_split(split: str, size: int):
    """Coloured noise, one tint per class. Tests the code only: scores mean nothing."""
    n, seed = {"train": (256, 0), "val": (64, 1), "test": (64, 2)}[split]
    rng = np.random.default_rng(seed)
    tints = np.random.default_rng(42).integers(40, 215, (len(CLASS_NAMES), 3))
    labels = np.arange(n, dtype=np.int64) % len(CLASS_NAMES)
    images = tints[labels][:, None, None, :] + rng.normal(0, 25, (n, size, size, 3))
    return images.clip(0, 255).astype(np.uint8), labels


class CellDataset(Dataset):
    def __init__(self, images, labels, augment: bool = False):
        self.images, self.labels = images, labels
        # Cells have no natural "up", so flips and rotations keep the label valid.
        # Colour changes stay mild because stain colour helps identify the cell.
        self.augment = v2.Compose([
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(),
            v2.RandomRotation(20, fill=255),
            v2.ColorJitter(brightness=0.1, contrast=0.1),
        ]) if augment else None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        image = self.images[i]
        if self.augment:
            t = torch.from_numpy(image.copy()).permute(2, 0, 1)
            image = self.augment(t).permute(1, 2, 0).numpy()
        return torch.from_numpy(preprocess(image[None])[0]), int(self.labels[i])


def make_loader(images, labels, batch_size=128, train=False, augment=False, workers=2):
    return DataLoader(
        CellDataset(images, labels, augment=augment),
        batch_size=batch_size, shuffle=train, num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
