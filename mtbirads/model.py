"""MTBIRADSNet. One class covers A1 to A5, so variants differ only by switches."""
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from .config import N_DENSITY


class DensityPrior(nn.Module):
    """FiLM modulation by the recorded ACR density, plus a density prediction head.

    The head reads the features before modulation. Reading them afterwards would
    let it copy the density it was just given.
    """

    def __init__(self, d, embed):
        super().__init__()
        self.embed = nn.Embedding(N_DENSITY + 1, embed)     # last slot: not recorded
        self.film = nn.Sequential(nn.Linear(embed, 128), nn.GELU(), nn.Linear(128, 2 * d))
        self.head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.5),
                                  nn.Linear(128, 64), nn.GELU(), nn.Linear(64, N_DENSITY))

    def forward(self, density, x):
        """density: (B, 5) one-hot, or a blend of two one-hots under MixUp."""
        gamma, beta = self.film(density.to(self.embed.weight.dtype) @ self.embed.weight).chunk(2, 1)
        return (1 + gamma) * x + beta, self.head(x)


class PatchTokens(nn.Module):
    def __init__(self, d, side):
        super().__init__()
        self.proj = nn.Conv2d(d, d, 1)
        self.pos = nn.Parameter(torch.randn(1, d, side, side) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        x = self.proj(x)
        pos = self.pos
        if pos.shape[-2:] != x.shape[-2:]:
            pos = nn.functional.interpolate(pos, x.shape[-2:], mode="bilinear", align_corners=False)
        x = (x + pos).flatten(2).transpose(1, 2)
        return self.norm(torch.cat([self.cls.expand(len(x), -1, -1), x], 1))


class MTBIRADSNet(nn.Module):
    def __init__(self, cfg, aux_heads, transformer=True, multitask=True, density=True):
        super().__init__()
        d = cfg.d_model
        self.unet = smp.Unet("efficientnet-b4", encoder_weights=cfg.encoder_weights,
                             in_channels=3, classes=1)
        # Extra lesion map read from the stride-8 encoder features.
        self.deep_sup = nn.Conv2d(self.unet.encoder.out_channels[-3], 1, 1)
        self.shortcut = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(d, 256),
                                      nn.GELU(), nn.Dropout(0.3), nn.Linear(256, d))
        self.tokens = self.transformer = self.prior = None
        if transformer:
            layer = nn.TransformerEncoderLayer(d, cfg.nhead, 4 * d, 0.1, "gelu",
                                               batch_first=True, norm_first=True)
            self.tokens = PatchTokens(d, cfg.img_size // 32)
            self.transformer = nn.TransformerEncoder(layer, cfg.n_layers, nn.LayerNorm(d),
                                                     enable_nested_tensor=False)
        if density:
            self.prior = DensityPrior(d, cfg.density_embed)
        self.aux = nn.ModuleDict({
            k: nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 2))
            for k in (aux_heads if multitask else [])})
        fused = 2 * d + 2 * len(self.aux) + cfg.meta_dim
        self.gate = nn.Sequential(nn.Linear(fused, fused), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused), nn.Linear(fused, 256), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 2))

    def forward(self, image, meta, density):
        feats = self.unet.encoder(image)
        out = dict(seg=self.unet.segmentation_head(self.unet.decoder(feats)),
                   seg_deep=self.deep_sup(feats[-3]))
        cnn = self.shortcut(feats[-1])
        x = cnn if self.transformer is None else self.transformer(self.tokens(feats[-1]))[:, 0]
        if self.prior is not None:
            x, out["density"] = self.prior(density, x)
        aux = [head(x) for head in self.aux.values()]
        if aux:
            out["aux"] = torch.stack(aux, 1)            # (B, heads, 2)
        f = torch.cat([x, cnn, *aux, meta], 1)
        out["cls"] = self.classifier(f * self.gate(f) + f)
        return out
