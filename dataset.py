"""
Dataset Loader for pix2pix cGAN
Expects side-by-side paired images: [input | target] in one PNG/JPG file.
"""

import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class Pix2PixDataset(Dataset):
    """
    Loads paired images stored as: [A | B] side-by-side in a single file.
    A = input image (e.g., sketch / edges / map)
    B = target image (e.g., photo / satellite)
    """

    def __init__(self, root_dir: str, image_size: int = 256, augment: bool = True):
        self.root_dir   = root_dir
        self.image_size = image_size
        self.augment    = augment
        self.files      = sorted([
            f for f in os.listdir(root_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])
        if len(self.files) == 0:
            raise FileNotFoundError(f"No images found in: {root_dir}")

    # ── transforms ──────────────────────────────────────────────────────────
    def _base_transform(self, img: Image.Image) -> torch.Tensor:
        t = T.Compose([
            T.Resize((self.image_size, self.image_size), Image.BICUBIC),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),   # → [-1, 1]
        ])
        return t(img)

    def _augment_pair(self, a: Image.Image, b: Image.Image):
        """Random horizontal flip + random crop (same for both images)."""
        # Random horizontal flip
        if np.random.rand() > 0.5:
            a = T.functional.hflip(a)
            b = T.functional.hflip(b)

        # Resize slightly larger then random crop
        bigger = int(self.image_size * 1.12)
        a = a.resize((bigger, bigger), Image.BICUBIC)
        b = b.resize((bigger, bigger), Image.BICUBIC)

        i, j, h, w = T.RandomCrop.get_params(a, (self.image_size, self.image_size))
        a = T.functional.crop(a, i, j, h, w)
        b = T.functional.crop(b, i, j, h, w)
        return a, b

    # ── __getitem__ ─────────────────────────────────────────────────────────
    def __getitem__(self, idx):
        path = os.path.join(self.root_dir, self.files[idx])
        img  = Image.open(path).convert("RGB")

        # Split side-by-side image into A and B
        w, h = img.size
        half = w // 2
        img_a = img.crop((0,    0, half, h))   # left  → input
        img_b = img.crop((half, 0, w,    h))   # right → target

        if self.augment:
            img_a, img_b = self._augment_pair(img_a, img_b)

        return self._base_transform(img_a), self._base_transform(img_b)

    def __len__(self):
        return len(self.files)
