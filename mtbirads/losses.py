"""Multi-task loss with learned task weights (Kendall et al., 2018)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IGNORE, N_DENSITY


def tversky(logits, target, alpha, beta, eps=1e-6):
    p, dims = torch.sigmoid(logits), (1, 2, 3)
    tp = (p * target).sum(dims)
    fn = (target * (1 - p)).sum(dims)
    fp = ((1 - target) * p).sum(dims)
    return 1 - (tp + eps) / (tp + alpha * fn + beta * fp + eps)


class EdgeBCE(nn.Module):
    """Binary cross-entropy with extra weight on lesion borders."""

    def __init__(self):
        super().__init__()
        gx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]])
        self.register_buffer("kernel", torch.stack([gx, gx.T])[:, None])

    def forward(self, logits, target):
        edge = F.conv2d(target, self.kernel, padding=1).square().sum(1, keepdim=True).sqrt()
        edge = edge / edge.amax((1, 2, 3), keepdim=True).clamp(min=1e-6)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        return (bce * (1 + edge)).mean((1, 2, 3))


def classification_loss(logits, y, eps):
    """0.6 x class-weighted label-smoothed CE + 0.4 x focal, as in the paper."""
    logp = F.log_softmax(logits, 1)
    soft = F.one_hot(y, 2) * (1 - 2 * eps) + eps
    smooth = -(soft * logp * logp.new_tensor([1.0, 3.0])).sum(1).mean()
    ce = F.nll_loss(logp, y, reduction="none")
    alpha = torch.where(y == 1, 0.75, 0.25)
    return 0.6 * smooth + 0.4 * (alpha * (1 - torch.exp(-ce)) ** 2 * ce).mean()


class MultiTaskLoss(nn.Module):
    """Each active task has one learned log-variance, trained by the optimiser.

    Tasks a variant does not have get no log-variance. Otherwise their weight
    would drift without limit and lower the loss for free.
    """

    def __init__(self, cfg, aux_pos_weight=None, multitask=True, density=True):
        super().__init__()
        self.cfg = cfg
        self.edge = EdgeBCE()
        self.weight = {"seg": cfg.seg_w, "cls": cfg.cls_w, "deep": cfg.deep_sup_w}
        if density:
            self.weight["density"] = cfg.density_w
        if multitask and aux_pos_weight is not None and len(aux_pos_weight):
            self.weight["aux"] = cfg.aux_w
            self.register_buffer("aux_pos", torch.as_tensor(aux_pos_weight, dtype=torch.float32))
        self.log_vars = nn.ParameterDict({k: nn.Parameter(torch.zeros(())) for k in self.weight})

    def task_losses(self, pred, t):
        out, mask, has = {}, t["mask"], t["has_mask"]
        n = has.sum()
        if n > 0:
            # Tversky is undefined without a lesion, so those images use BCE only.
            lesion = has * (mask.sum((1, 2, 3)) > 0).float()
            tv = tversky(pred["seg"], mask, self.cfg.tversky_alpha, self.cfg.tversky_beta)
            out["seg"] = ((tv * lesion).sum() / lesion.sum().clamp(min=1)
                          + self.cfg.boundary_w * (self.edge(pred["seg"], mask) * has).sum() / n)
            small = F.adaptive_max_pool2d(mask, pred["seg_deep"].shape[-2:])
            deep = F.binary_cross_entropy_with_logits(pred["seg_deep"], small, reduction="none")
            out["deep"] = (deep.mean((1, 2, 3)) * has).sum() / n
        out["cls"] = classification_loss(pred["cls"], t["label"], self.cfg.label_smooth)
        if "density" in self.weight:
            y = t["density"].argmax(1)
            known = y < N_DENSITY
            if known.any():
                out["density"] = F.cross_entropy(pred["density"][known], y[known],
                                                 label_smoothing=self.cfg.density_smooth)
        if "aux" in self.weight:
            y = t["aux"]
            valid = y != IGNORE
            if valid.any():
                margin = pred["aux"][..., 1] - pred["aux"][..., 0]
                each = F.binary_cross_entropy_with_logits(
                    margin, y.clamp(min=0).float(), pos_weight=self.aux_pos, reduction="none")
                out["aux"] = each[valid].mean()
        return out

    def forward(self, pred, t, mix=None):
        """mix = (targets of the paired images, lam). It applies to every task."""
        pred = {k: v.float() for k, v in pred.items()}
        parts = self.task_losses(pred, t)
        if mix is not None:
            other, lam = self.task_losses(pred, mix[0]), mix[1]
            zero = pred["cls"].new_zeros(())
            parts = {k: lam * parts.get(k, zero) + (1 - lam) * other.get(k, zero)
                     for k in parts.keys() | other.keys()}
        total = 0
        for k, v in parts.items():
            s = self.log_vars[k]
            total = total + self.weight[k] * v * torch.exp(-s) + 0.5 * s
        return total, {k: v.detach() for k, v in parts.items()}

    def effective_weights(self):
        return {k: self.weight[k] * float(torch.exp(-v.detach())) for k, v in self.log_vars.items()}


def mixup(batch, alpha, rng):
    """Blend images and model inputs. Return the paired targets for the loss."""
    lam = float(rng.beta(alpha, alpha))
    perm = torch.as_tensor(rng.permutation(len(batch["image"])), device=batch["image"].device)
    paired = {k: v[perm] for k, v in batch.items()}
    inputs = {k: lam * batch[k] + (1 - lam) * paired[k] for k in ("image", "meta", "density")}
    return inputs, (paired, lam)
