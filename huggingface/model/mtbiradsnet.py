"""MTBIRADSNet inference: network definition, preprocessing and prediction.

The layers and the preprocessing follow the original training notebook, so the
released weights load with no missing or unexpected keys.

    from mtbiradsnet import MTBIRADSNet, load_image, predict

    model = MTBIRADSNet.from_pretrained("path/or/hub-id")
    result = predict(model, load_image("mammogram.dcm"), density=2, view="MLO")

Research use only. Not a medical device.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

DEFAULT_CONFIG = {
    "encoder_name": "efficientnet-b4",
    "img_size": 512,
    "d_model": 448,
    "nhead": 8,
    "n_layers": 4,
    "n_density": 4,
    "density_embed": 64,
    "meta_dim": 5,
    "cls_threshold": 0.5391,
    "seg_threshold": 0.80,
}


class DensityPrior(nn.Module):
    """Scales and shifts (FiLM) the global feature by ACR breast density."""

    def __init__(self, n_density: int, embed_dim: int, d_model: int):
        super().__init__()
        self.embed = nn.Embedding(n_density, embed_dim)
        self.film_fc = nn.Sequential(
            nn.Linear(embed_dim, 128), nn.GELU(), nn.Linear(128, 2 * d_model)
        )
        self.density_head = nn.Sequential(
            nn.Linear(d_model, 128), nn.GELU(), nn.Dropout(0.5),
            nn.Linear(128, 64), nn.GELU(),
            nn.Linear(64, n_density),
        )

    def forward(self, density_idx, features):
        gamma, beta = self.film_fc(self.embed(density_idx)).chunk(2, dim=-1)
        return (1 + gamma) * features + beta, self.density_head(features)


class PatchEmbedding(nn.Module):
    """Turns the CNN feature map into tokens with a learned position and CLS token."""

    def __init__(self, in_channels: int, d_model: int, grid: int = 16):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=1)
        self.pos = nn.Parameter(torch.randn(1, grid * grid, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        pos = self.pos
        if x.shape[1] != pos.shape[1]:
            pos = F.interpolate(
                pos.permute(0, 2, 1), size=x.shape[1], mode="linear", align_corners=False
            ).permute(0, 2, 1)
        cls = self.cls.expand(x.shape[0], -1, -1)
        return self.norm(torch.cat([cls, x + pos], dim=1))


class MTBIRADSNet(nn.Module):
    """EfficientNet-B4 U-Net with a transformer branch and density conditioning."""

    AUX_HEADS = {
        "shape": 3, "margin": 2, "m_ind": 2, "m_mic": 2,
        "m_spi": 2, "calc_type": 3, "calc_dist": 3,
    }

    def __init__(self, config: dict | None = None):
        super().__init__()
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        cfg = self.config
        d = cfg["d_model"]

        # encoder_weights=None: the checkpoint supplies every weight.
        self.unet = smp.Unet(
            encoder_name=cfg["encoder_name"], encoder_weights=None, in_channels=3, classes=1
        )
        self.patch_embed = PatchEmbedding(d, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=cfg["nhead"], dim_feedforward=d * 4, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=cfg["n_layers"], norm=nn.LayerNorm(d), enable_nested_tensor=False
        )
        self.density_prior = DensityPrior(cfg["n_density"], cfg["density_embed"], d)
        # Used for deep supervision in training only; kept so the checkpoint loads strictly.
        self.deep_sup = nn.Conv2d(56, 1, kernel_size=1)
        self.aux_heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, n))
            for name, n in self.AUX_HEADS.items()
        })
        self.cnn_shortcut = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, d),
        )
        fused = 2 * d + sum(self.AUX_HEADS.values()) + cfg["meta_dim"]
        self.gate = nn.Sequential(nn.Linear(fused, fused), nn.Sigmoid())
        self.cls_head = nn.Sequential(
            nn.LayerNorm(fused),
            nn.Linear(fused, 256), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, x, meta, density_idx):
        feats = self.unet.encoder(x)
        bottom = feats[-1]
        seg = self.unet.segmentation_head(self.unet.decoder(feats))

        cls_token = self.transformer(self.patch_embed(bottom))[:, 0]
        modulated, density_logits = self.density_prior(density_idx, cls_token)
        aux = {name: head(modulated) for name, head in self.aux_heads.items()}

        fused = torch.cat([modulated, self.cnn_shortcut(bottom), *aux.values(), meta], dim=1)
        logits = self.cls_head(fused * self.gate(fused) + fused)
        return {"seg": seg, "cls": logits, "density_logits": density_logits, **aux}

    @classmethod
    def from_pretrained(cls, name_or_path: str, device: str | torch.device = "cpu"):
        """Load `config.json` and `model.safetensors` from a folder or a Hub model id."""
        folder = Path(name_or_path)
        if not folder.is_dir():
            from huggingface_hub import snapshot_download

            folder = Path(snapshot_download(
                name_or_path, allow_patterns=["config.json", "model.safetensors"]
            ))
        model = cls(json.loads((folder / "config.json").read_text()))
        model.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
        return model.eval().to(device)


def load_image(path: str | Path) -> np.ndarray:
    """Read a DICOM, PNG or JPEG mammogram as a 2-D float array, bright tissue on dark."""
    path = Path(path)
    if path.suffix.lower() in {".dcm", ".dicom"}:
        import pydicom

        dcm = pydicom.dcmread(path)
        image = dcm.pixel_array.astype(np.float32)
        if image.ndim != 2:
            raise ValueError("Expected a single-frame greyscale mammogram.")
        if dcm.get("PhotometricInterpretation") == "MONOCHROME1":
            image = image.max() - image
        return image
    image = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Could not read this file. Use a DICOM, PNG or JPEG mammogram.")
    return image.astype(np.float32)


def preprocess(image: np.ndarray, size: int = 512) -> tuple[torch.Tensor, np.ndarray]:
    """Same steps as training: clip to 1-99 %, resize, stack raw / CLAHE / sharpened."""
    low, high = np.percentile(image, (1, 99))
    image = np.clip(image, low, high)
    if image.max() - image.min() < 1e-6:
        raise ValueError("The image has no contrast.")
    image = (image - image.min()) / (image.max() - image.min() + 1e-6) * 255
    grey = cv2.resize(image.astype(np.uint8), (size, size))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(grey)
    sharp = cv2.addWeighted(grey, 1.5, cv2.GaussianBlur(grey, (5, 5), 0), -0.5, 0)
    stacked = np.stack([grey, clahe, sharp]).astype(np.float32) / 255.0
    return torch.from_numpy(stacked).unsqueeze(0), grey


@dataclass
class Prediction:
    probability: float        # model score for BI-RADS 4 or higher, not calibrated
    suspicious: bool          # probability >= threshold
    lesion_probability: np.ndarray  # float map, size x size
    lesion_mask: np.ndarray   # bool map, size x size
    grey: np.ndarray          # the uint8 image the model saw


@torch.inference_mode()
def predict(
    model: MTBIRADSNet,
    image: np.ndarray,
    density: int,
    view: str,
    cls_threshold: float | None = None,
    seg_threshold: float | None = None,
) -> Prediction:
    """Score one mammogram. `density` is ACR 1-4 and `view` is "CC" or "MLO"."""
    if density not in (1, 2, 3, 4):
        raise ValueError("density must be 1, 2, 3 or 4.")
    if view not in ("CC", "MLO"):
        raise ValueError('view must be "CC" or "MLO".')
    cfg = model.config
    cls_threshold = cfg["cls_threshold"] if cls_threshold is None else cls_threshold
    seg_threshold = cfg["seg_threshold"] if seg_threshold is None else seg_threshold
    device = next(model.parameters()).device

    x, grey = preprocess(image, cfg["img_size"])
    # The three constants held no information in training either.
    meta = torch.tensor([[density / 4.0, 0.5, float(view == "MLO"), 0.5, 0.0]])
    out = model(x.to(device), meta.to(device), torch.tensor([density - 1], device=device))

    probability = out["cls"].softmax(dim=1)[0, 1].item()
    lesion = out["seg"].sigmoid()[0, 0].float().cpu().numpy()
    return Prediction(
        probability, probability >= cls_threshold, lesion, lesion > seg_threshold, grey
    )
