"""One configuration shared by every ablation variant and every fold."""
import json
import os
from dataclasses import asdict, dataclass

import numpy as np

N_DENSITY = 4          # ACR categories 1-4
UNKNOWN_DENSITY = 4    # embedding slot used when no density was recorded
IGNORE = -100          # label value skipped by the density and descriptor losses


@dataclass
class Config:
    # data
    img_size: int = 512
    n_folds: int = 5
    split_seed: int = 42

    # optimisation (values from Tables 2 and 3 of the paper)
    batch_size: int = 4
    accum_steps: int = 2
    epochs: int = 80
    patience: int = 15
    lr: float = 1e-4
    backbone_lr_mult: float = 0.1
    log_var_lr: float = 1e-3      # task weights; no weight decay
    weight_decay: float = 1e-3
    warmup_epochs: int = 2
    grad_clip: float = 1.0
    mixup_alpha: float = 0.2
    mixup_prob: float = 0.5
    num_workers: int = 2

    # loss
    label_smooth: float = 0.10
    density_smooth: float = 0.25
    tversky_alpha: float = 0.7
    tversky_beta: float = 0.3
    seg_w: float = 1.0
    cls_w: float = 2.0
    aux_w: float = 0.3
    density_w: float = 0.15
    boundary_w: float = 0.5
    deep_sup_w: float = 0.4

    # model
    encoder_weights: str = "imagenet"
    d_model: int = 448
    nhead: int = 8
    n_layers: int = 4
    density_embed: int = 64
    meta_dim: int = 1             # view only; density enters through the prior alone

    # checkpointing
    save_every: int = 5

    # CBIS-DDSM fine-tuning
    ft_epochs: int = 15
    ft_patience: int = 5
    ft_backbone_lr: float = 1e-5
    ft_head_lr: float = 5e-5
    ft_weight_decay: float = 1e-4
    ft_accum_steps: int = 4


# Every variant uses the same Config. Only these three switches differ.
VARIANTS = {
    "A1_CNN_Only":            dict(transformer=False, multitask=False, density=False),
    "A2_CNN_Transformer":     dict(transformer=True,  multitask=False, density=False),
    "A3_CNN_Trans_Multitask": dict(transformer=True,  multitask=True,  density=False),
    "A4_CNN_Trans_Density":   dict(transformer=True,  multitask=False, density=True),
    "A5_Full_Model":          dict(transformer=True,  multitask=True,  density=True),
}
PROPOSED = "A5_Full_Model"


def _plain(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def save_json(obj, path):
    """Write to a temporary file first, so a disconnect cannot leave half a file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_plain)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def freeze_config(cfg, path):
    """Save the config on the first run and refuse to mix settings afterwards."""
    now = asdict(cfg)
    if os.path.exists(path):
        old = load_json(path)
        changed = {k: (old.get(k), v) for k, v in now.items() if old.get(k) != v}
        if changed:
            raise ValueError(
                f"Settings differ from the ones saved in {path}: {changed}. "
                "Use a new output folder so results from different settings are not mixed.")
    else:
        save_json(now, path)
