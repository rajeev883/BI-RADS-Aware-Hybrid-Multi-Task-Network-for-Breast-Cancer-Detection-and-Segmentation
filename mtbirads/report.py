"""Tables and figures, computed only from saved per-image predictions."""
import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .config import PROPOSED, VARIANTS, load_json, save_json
from .metrics import PatientBootstrap, holm, interval, paired_p, run_metrics

INK, MUTED, BLUE, GRID = "#191919", "#666666", "#257de0", "#e4e4e4"
MIN_PER_CLASS = 10      # below this, a density-stratum AUC is not reported
DTYPES = {"image_id": str, "patient_id": str}


def load_cv(out):
    tables = {}
    for done in sorted(glob.glob(os.path.join(out, "runs", "*", "seed*", "fold*", "done.json"))):
        d = load_json(done)
        tables[(d["variant"], d["seed"], d["fold"])] = pd.read_csv(
            os.path.join(os.path.dirname(done), "test_predictions.csv"), dtype=DTYPES)
    return tables


def complete_seeds(tables, variant, n_folds):
    seeds = {s for v, s, _ in tables if v == variant}
    return sorted(s for s in seeds if all((variant, s, f) in tables for f in range(n_folds)))


def _average(tables, keys, boot):
    """Mean over runs, as {metric: (estimate, bootstrap draws)}."""
    point, draws = {}, {}
    for k in keys:
        t = tables[k]
        for m, v in run_metrics(t, np.ones((1, len(t)))).items():
            point.setdefault(m, []).append(v[0])
        for m, v in run_metrics(t, boot.weights(t)).items():
            draws.setdefault(m, []).append(v)
    return ({m: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for m, v in point.items()},
            {m: np.mean(v, 0) for m, v in draws.items()})


def cv_summary(tables, n_folds, boot):
    """Fold means over complete seeds, with SDs and patient-bootstrap intervals."""
    rows, draws, used = [], {}, {}
    for variant in VARIANTS:
        seeds = complete_seeds(tables, variant, n_folds)
        if not seeds:
            continue
        used[variant] = seeds
        keys = [(variant, s, f) for s in seeds for f in range(n_folds)]
        est, dr = _average(tables, keys, boot)
        draws[variant] = dr
        per = pd.DataFrame([dict(seed=s, fold=f, **{m: v[0] for m, v in run_metrics(
            tables[(variant, s, f)], np.ones((1, len(tables[(variant, s, f)])))).items()})
            for _, s, f in keys])
        for m, e in est.items():
            # The majority rate is a reference line, not an estimate, so it has no interval.
            lo, hi = (np.nan, np.nan) if m == "density_majority_rate" else interval(dr[m])
            rows.append(dict(
                variant=variant, metric=m, mean=e, ci_low=lo, ci_high=hi,
                sd_folds=per.groupby("fold")[m].mean().std(ddof=1),
                sd_seeds=per.groupby("seed")[m].mean().std(ddof=1) if len(seeds) > 1 else np.nan,
                n_seeds=len(seeds), n_folds=n_folds))
    return pd.DataFrame(rows), draws, used


def compare(tables, n_folds, boot, used, metric):
    """Proposed model minus each other variant, on the seeds both completed."""
    rows = []
    for v in VARIANTS:
        if v == PROPOSED or v not in used or PROPOSED not in used:
            continue
        seeds = sorted(set(used[v]) & set(used[PROPOSED]))
        if not seeds:
            continue
        pair = [_average(tables, [(name, s, f) for s in seeds for f in range(n_folds)], boot)
                for name in (PROPOSED, v)]
        diff = pair[0][1][metric] - pair[1][1][metric]
        lo, hi = interval(diff)
        rows.append(dict(metric=metric, comparison=f"{PROPOSED} - {v}", seeds=len(seeds),
                         difference=pair[0][0][metric] - pair[1][0][metric],
                         ci_low=lo, ci_high=hi, p=paired_p(diff)))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_holm"] = holm(t["p"])
    return t


def density_strata(tables, seeds, n_folds, boot):
    """AUC within each ACR category. Only images from the same fold are compared."""
    rows = []
    for d in range(4):
        num, den, bnum, bden = 0.0, 0.0, 0.0, 0.0
        first = pd.concat([tables[(PROPOSED, seeds[0], f)] for f in range(n_folds)])
        sub = first[first["density"] == d]
        pos, neg = int((sub["label"] == 1).sum()), int((sub["label"] == 0).sum())
        row = dict(acr=d + 1, images=len(sub), positive=pos, negative=neg,
                   auc_roc=np.nan, ci_low=np.nan, ci_high=np.nan)
        if min(pos, neg) >= MIN_PER_CLASS:
            for s in seeds:
                for f in range(n_folds):
                    t = tables[(PROPOSED, s, f)]
                    keep = (t["density"] == d).to_numpy()
                    y, p = t["label"].to_numpy(), t["prob"].to_numpy()
                    a, b = keep & (y == 1), keep & (y == 0)
                    if not (a.any() and b.any()):
                        continue
                    m = (p[a][:, None] > p[b][None]) + 0.5 * (p[a][:, None] == p[b][None])
                    w = boot.weights(t)
                    num, den = num + m.sum(), den + m.size
                    bnum = bnum + ((w[:, a] @ m) * w[:, b]).sum(1)
                    bden = bden + w[:, a].sum(1) * w[:, b].sum(1)
            if den:
                with np.errstate(divide="ignore", invalid="ignore"):
                    lo, hi = interval(bnum / bden)
                row.update(auc_roc=num / den, ci_low=lo, ci_high=hi)
        row["note"] = "" if np.isfinite(row["auc_roc"]) else \
            f"not estimated: fewer than {MIN_PER_CLASS} images in one class"
        rows.append(row)
    return pd.DataFrame(rows)


def cbis_summary(out, boot_draws=2000):
    rows = []
    for regime in ("zero_shot", "fine_tuned"):
        paths = sorted(glob.glob(os.path.join(out, "cbis", regime, "*", "done.json")))
        tables = {os.path.dirname(p): pd.read_csv(
            os.path.join(os.path.dirname(p), "test_predictions.csv"), dtype=DTYPES) for p in paths}
        if not tables:
            continue
        est, dr = _average(tables, list(tables), PatientBootstrap(tables, boot_draws))
        t0 = next(iter(tables.values()))
        for m, e in est.items():
            lo, hi = (np.nan, np.nan) if m == "density_majority_rate" else interval(dr[m])
            rows.append(dict(regime=regime, metric=m, mean=e, ci_low=lo, ci_high=hi,
                             models=len(tables), images=len(t0),
                             patients=t0["patient_id"].nunique(),
                             images_with_mask=int(t0["has_mask"].sum())))
    return pd.DataFrame(rows)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def ablation_figure(summary, path):
    have = [v for v in VARIANTS if v in set(summary["variant"])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 0.55 * len(have) + 1.4), sharey=True)
    for ax, m, title in zip(axes, ("auc_roc", "dice_lesion"),
                            ("AUC-ROC", "Dice, lesion-containing images")):
        t = summary[summary["metric"] == m].set_index("variant").loc[have]
        y = np.arange(len(have))[::-1]
        ax.hlines(y, t["ci_low"], t["ci_high"], color=BLUE, lw=2)
        ax.plot(t["mean"], y, "o", color=BLUE, ms=8, mec="white", mew=1.5)
        for yy, v in zip(y, t["mean"]):
            ax.annotate(f"{v:.3f}", (v, yy), (0, 8), textcoords="offset points", ha="center",
                        color=INK, fontsize=9)
        ax.set_yticks(y, [v.replace("_", " ") for v in have], color=INK)
        ax.set_ylim(-0.6, len(have) - 0.2)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        _style(ax)
    fig.text(0.01, 0.01, "Dot: mean over folds and seeds. Line: 95% patient-bootstrap interval.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def roc_figure(tables, seeds, n_folds, summary, path):
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    for s in seeds:
        for f in range(n_folds):
            t = tables[(PROPOSED, s, f)]
            fpr, tpr, _ = roc_curve(t["label"], t["prob"])
            ax.plot(fpr, tpr, color=BLUE, lw=1.2, alpha=0.5)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    r = summary[(summary["variant"] == PROPOSED) & (summary["metric"] == "auc_roc")].iloc[0]
    ax.set_title(f"Each line is one test fold ({n_folds} folds x {len(seeds)} seeds)\n"
                 f"Mean AUC-ROC {r['mean']:.3f} (95% CI {r['ci_low']:.3f} to {r['ci_high']:.3f})",
                 loc="left", fontsize=10, color=INK)
    ax.set_xlabel("1 - specificity", color=INK)
    ax.set_ylabel("Sensitivity", color=INK)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID, lw=0.8)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def contact_sheet(cache, ids, path, titles=None, columns=10):
    """Reference masks outlined on the images, for checking by eye."""
    rows = int(np.ceil(len(ids) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(1.6 * columns, 1.8 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), ids):
        k = cache.pos[str(i)]
        ax.imshow(cache.images[k], cmap="gray")
        lines, _ = cv2.findContours(cache.masks[k], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in lines:
            c = np.vstack([c[:, 0], c[:1, 0]])
            ax.plot(c[:, 0], c[:, 1], color="#ffd400", lw=1)
        ax.set_title(titles[str(i)] if titles else str(i), fontsize=6, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def build(out, n_folds, seeds_planned, draws=2000):
    """Write every table and figure that the finished runs support."""
    folder = os.path.join(out, "report")
    os.makedirs(folder, exist_ok=True)
    tables = load_cv(out)
    planned = len(VARIANTS) * len(seeds_planned) * n_folds
    status = dict(cv_runs_done=len(tables), cv_runs_planned=planned,
                  complete=len(tables) >= planned)
    result = dict(status=status)
    if any(complete_seeds(tables, v, n_folds) for v in VARIANTS):
        boot = PatientBootstrap(tables, draws)
        summary, _, used = cv_summary(tables, n_folds, boot)
        status["seeds_used"] = used
        result["cv"] = summary
        summary.to_csv(os.path.join(folder, "cv_summary.csv"), index=False)
        ablation_figure(summary, os.path.join(folder, "ablation.png"))
        cmp = pd.concat([compare(tables, n_folds, boot, used, m)
                         for m in ("auc_roc", "dice_lesion")], ignore_index=True)
        if len(cmp):
            result["comparisons"] = cmp
            cmp.to_csv(os.path.join(folder, "ablation_comparisons.csv"), index=False)
        if PROPOSED in used:
            result["density"] = density_strata(tables, used[PROPOSED], n_folds, boot)
            result["density"].to_csv(os.path.join(folder, "density_strata.csv"), index=False)
            roc_figure(tables, used[PROPOSED], n_folds, summary, os.path.join(folder, "roc.png"))
    cbis = cbis_summary(out, draws)
    if len(cbis):
        result["cbis"] = cbis
        cbis.to_csv(os.path.join(folder, "cbis_summary.csv"), index=False)
    save_json(status, os.path.join(folder, "status.json"))
    return result
