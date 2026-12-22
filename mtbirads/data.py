"""In-memory image cache, augmentation and loaders."""
import os

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .config import N_DENSITY


class Cache:
    """uint8 images and masks at network size, built once and stored on disk."""

    def __init__(self, ids, images, masks, has_mask):
        self.images, self.masks, self.has_mask = images, masks, has_mask
        self.pos = {str(i): k for k, i in enumerate(ids)}
        self.ids = [str(i) for i in ids]

    @classmethod
    def build(cls, ids, load, size, path=None):
        """load(k) returns (image, mask or None) for the k-th id."""
        ids = [str(i) for i in ids]
        if path and os.path.exists(path):
            z = np.load(path)
            if z["ids"].tolist() == ids and z["images"].shape[1] == size:
                return cls(ids, z["images"], z["masks"], z["has_mask"])
        images = np.zeros((len(ids), size, size), np.uint8)
        masks = np.zeros_like(images)
        has = np.zeros(len(ids), bool)
        for k in range(len(ids)):
            image, mask = load(k)
            images[k] = image
            if mask is not None:
                masks[k], has[k] = mask, True
        if path:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            tmp = path + ".tmp.npz"
            np.savez(tmp, ids=np.array(ids), images=images, masks=masks,
                     has_mask=has)
            os.replace(tmp, path)
        return cls(ids, images, masks, has)


def train_transforms(seed):
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.5),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.9, 1.1), rotate=(-15, 15), p=0.6),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.GridDistortion(num_steps=5, distort_limit=0.1, p=0.3),
        A.GaussNoise(std_range=(0.0088, 0.0196), p=0.3),
        A.CLAHE(clip_limit=3.0, p=0.3),
        A.ElasticTransform(alpha=60, sigma=6, p=0.3),
        A.CoarseDropout(num_holes_range=(1, 6), hole_height_range=(8, 32),
                        hole_width_range=(8, 32), fill=0, p=0.3),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
    ], seed=seed)


def three_channels(gray, clahe):
    sharp = cv2.addWeighted(gray, 1.5, cv2.GaussianBlur(gray, (5, 5), 0), -0.5, 0)
    return np.stack([gray, clahe.apply(gray), sharp])


class MammoDataset(Dataset):
    """table needs image_id, label, density and view. aux is (N, n_heads)."""

    def __init__(self, table, cache, aux, augment_seed=None):
        self.table = table.reset_index(drop=True)
        self.cache = cache
        self.aux = aux
        self.tf = None if augment_seed is None else train_transforms(augment_seed)
        self.rows = [cache.pos[str(i)] for i in self.table["image_id"]]
        self.density = np.eye(N_DENSITY + 1, dtype=np.float32)[self.table["density"]]
        self.view = (self.table["view"] == "MLO").to_numpy(np.float32)
        self.label = self.table["label"].to_numpy(np.int64)

    def __len__(self):
        return len(self.table)

    def __getitem__(self, i):
        k = self.rows[i]
        image, mask = self.cache.images[k], self.cache.masks[k]
        if self.tf is not None:
            a = self.tf(image=image, mask=mask)
            image, mask = a["image"], a["mask"]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return dict(
            image=torch.from_numpy(three_channels(image, clahe).astype(np.float32) / 255),
            mask=torch.from_numpy((mask > 0).astype(np.float32))[None],
            has_mask=torch.tensor(float(self.cache.has_mask[k])),
            label=torch.tensor(self.label[i]),
            density=torch.from_numpy(self.density[i]),      # one-hot, so MixUp can blend it
            meta=torch.tensor([self.view[i]]),
            aux=torch.from_numpy(self.aux[i]),
            index=torch.tensor(i))


def train_loader(ds, cfg, seed):
    g = torch.Generator().manual_seed(seed)
    counts = np.bincount(ds.label, minlength=2)
    weights = torch.as_tensor(1.0 / counts[ds.label], dtype=torch.double)
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True, generator=g)
    return DataLoader(ds, cfg.batch_size, sampler=sampler, drop_last=True, generator=g,
                      num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available())


def eval_loader(ds, cfg):
    return DataLoader(ds, cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                      pin_memory=torch.cuda.is_available())
