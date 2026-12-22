"""Thresholds, per-image segmentation scores and patient-level bootstrap."""
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt

SEG_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


# ---------------------------------------------------------------- thresholds
def youden_threshold(y, p):
    """Cut-off with the best sensitivity + specificity, midway between scores."""
    s = np.unique(p)
    cuts = np.concatenate([[s[0] - 1e-6], (s[1:] + s[:-1]) / 2])
    j = [(p[y == 1] >= c).mean() + (p[y == 0] < c).mean() for c in cuts]
    return float(cuts[int(np.argmax(j))])


def dice(pred, ref):
    return 2 * float((pred & ref).sum()) / float(pred.sum() + ref.sum())


def segmentation_threshold(prob_maps, masks):
    """Cut-off with the best mean Dice over lesion-containing images."""
    refs = [(m, r.astype(bool)) for m, r in zip(prob_maps, masks) if r.any()]
    if not refs:
        raise ValueError("The selection set has no lesion masks")
    scores = [np.mean([dice(m >= t, r) for m, r in refs]) for t in SEG_GRID]
    k = int(np.argmax(scores))
    return float(SEG_GRID[k]), bool(k in (0, len(SEG_GRID) - 1))


# ------------------------------------------------------------- per-image scores
def _border(m):
    return m & ~binary_erosion(m, border_value=0)


def hd95(pred, ref):
    """95th percentile distance between the two borders, in network pixels.

    If the model misses the lesion entirely, the image diagonal is used. Every
    variant is therefore averaged over the same images.
    """
    if not pred.any():
        return float(np.hypot(*ref.shape))
    a, b = _border(pred), _border(ref)
    return float(max(np.percentile(distance_transform_edt(~b)[a], 95),
                     np.percentile(distance_transform_edt(~a)[b], 95)))


def score_image(prob_map, ref, threshold):
    pred, ref = prob_map >= threshold, ref.astype(bool)
    out = dict(lesion_px=int(ref.sum()), pred_px=int(pred.sum()),
               dice=np.nan, iou=np.nan, hd95=np.nan)
    if ref.any():
        d = dice(pred, ref)
        out.update(dice=d, iou=d / (2 - d), hd95=hd95(pred, ref))
    return out


# --------------------------------------------------------- weighted run metrics
def _ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def _pairs(y, p):
    pos, neg = p[y == 1][:, None], p[y == 0][None]
    return (pos > neg) + 0.5 * (pos == neg)


def run_metrics(t, w):
    """Metrics of one prediction table under image weights w, shaped (draws, images).

    w = 1 gives the ordinary estimate. Bootstrap counts give one value per draw.
    """
    y, p = t["label"].to_numpy(), t["prob"].to_numpy()
    called = (p >= t["cls_threshold"].to_numpy()).astype(float)
    wp, wn = w * (y == 1), w * (y == 0)
    P, N = wp.sum(1), wn.sum(1)
    tp, fp = wp @ called, wn @ called
    out = dict(
        auc_roc=_ratio(((w[:, y == 1] @ _pairs(y, p)) * w[:, y == 0]).sum(1), P * N),
        sensitivity=_ratio(tp, P), specificity=_ratio(N - fp, N),
        ppv=_ratio(tp, tp + fp), npv=_ratio(N - fp, N - fp + P - tp),
        f1=_ratio(2 * tp, tp + fp + P), accuracy=_ratio(tp + N - fp, P + N))
    order = np.argsort(-p, kind="stable")
    ctp, cfp = wp[:, order].cumsum(1), wn[:, order].cumsum(1)
    out["auc_pr"] = _ratio((wp[:, order] * np.nan_to_num(_ratio(ctp, ctp + cfp))).sum(1), P)

    lesion = t["dice"].notna().to_numpy()
    for k in ("dice", "iou", "hd95"):
        out[f"{k}_lesion"] = _ratio(w @ np.where(lesion, t[k].fillna(0), 0), w @ lesion)
    clear = (t["has_mask"].astype(bool) & (t["lesion_px"] == 0)).to_numpy()
    out["lesion_free_flagged"] = _ratio(w @ (clear & (t["pred_px"] > 0).to_numpy()), w @ clear)

    if "density_pred" in t and t["density_pred"].notna().any():
        known = (t["density"] < 4).to_numpy()
        hit = known & (t["density_pred"] == t["density"]).to_numpy()
        out["density_accuracy"] = _ratio(w @ hit, w @ known)
        share = np.stack([w @ (t["density"] == k).to_numpy() for k in range(4)])
        out["density_majority_rate"] = _ratio(share.max(0), w @ known)
    return out


# ------------------------------------------------------------ patient bootstrap
class PatientBootstrap:
    """Resample patients inside each test pool, with the same draws for all models."""

    def __init__(self, tables, draws=2000, seed=2026):
        """tables: {run key: table}. Each table names its test pool in column 'pool'."""
        rng = np.random.default_rng(seed)
        self.draws, self.counts = draws, {}
        pools = {}
        for t in tables.values():
            for pool, g in t.groupby("pool"):
                ids = set(g["patient_id"])
                if pools.setdefault(pool, ids) != ids:
                    raise ValueError(f"Runs disagree on the patients in test pool {pool}")
        for pool in sorted(pools):
            ids = sorted(pools[pool])
            c = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)
            self.counts[pool] = pd.DataFrame(c.T, index=ids)

    def weights(self, t):
        pool = t["pool"].iloc[0]
        return self.counts[pool].loc[t["patient_id"]].to_numpy(np.float64).T


def interval(draws):
    ok = draws[np.isfinite(draws)]
    return tuple(np.percentile(ok, [2.5, 97.5])) if len(ok) else (np.nan, np.nan)


def paired_p(diff):
    ok = diff[np.isfinite(diff)]
    tail = min((ok <= 0).sum(), (ok >= 0).sum())
    return float(min(1.0, 2 * (tail + 1) / (len(ok) + 1)))


def holm(p):
    p = np.asarray(p, float)
    order, out, worst = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, (len(p) - rank) * p[i])
        out[i] = min(1.0, worst)
    return out
