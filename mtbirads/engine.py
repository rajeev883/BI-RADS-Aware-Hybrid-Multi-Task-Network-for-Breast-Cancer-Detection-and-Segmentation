"""Training, checkpoint selection and one-time scoring of the test fold."""
import copy
import os
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from . import data, metrics
from .config import IGNORE, PROPOSED, VARIANTS, save_json
from .inbreast import aux_columns
from .losses import MultiTaskLoss, mixup
from .model import MTBIRADSNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_device(batch):
    return {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}


def autocast():
    return torch.autocast(DEVICE.type, enabled=AMP)


@torch.no_grad()
def predict(model, ds, cfg, keep_maps=False):
    """Return (table with one row per image, probability maps or None)."""
    model.eval()
    prob, dens, maps, lesion_dice = [], [], [], []
    for b in data.eval_loader(ds, cfg):
        b = to_device(b)
        with autocast():
            out = model(b["image"], b["meta"], b["density"])
        prob.append(torch.softmax(out["cls"].float(), 1)[:, 1].cpu())
        if "density" in out:
            dens.append(out["density"].argmax(1).cpu())
        seg = torch.sigmoid(out["seg"][:, 0].float())
        hit, ref = seg >= 0.5, b["mask"][:, 0] > 0
        for k in range(len(seg)):
            if ref[k].any():
                lesion_dice.append(float(2 * (hit[k] & ref[k]).sum() / (hit[k].sum() + ref[k].sum())))
        if keep_maps:
            maps.append(seg.half().cpu().numpy())
    t = ds.table[["image_id", "patient_id", "label", "density", "view"]].copy()
    t["prob"] = torch.cat(prob).numpy().astype(np.float64)
    if dens:
        t["density_pred"] = torch.cat(dens).numpy()
    t.attrs["dice_at_0.5"] = float(np.mean(lesion_dice)) if lesion_dice else float("nan")
    return t, (np.concatenate(maps) if keep_maps else None)


def select_thresholds(model, val_ds, cfg):
    """Both cut-offs come from the selection set, never from the test set."""
    t, maps = predict(model, val_ds, cfg, keep_maps=True)
    masks = [val_ds.cache.masks[k] for k in val_ds.rows]
    seg, edge = metrics.segmentation_threshold(maps, masks)
    return dict(cls=metrics.youden_threshold(t["label"].to_numpy(), t["prob"].to_numpy()),
                seg=seg, seg_at_grid_edge=edge), t


def score(model, ds, cfg, thresholds, pool):
    t, maps = predict(model, ds, cfg, keep_maps=True)
    t["pool"] = pool
    t["cls_threshold"], t["seg_threshold"] = thresholds["cls"], thresholds["seg"]
    t["has_mask"] = ds.cache.has_mask[ds.rows]
    blank = dict(lesion_px=0, pred_px=0, dice=np.nan, iou=np.nan, hd95=np.nan)
    rows = [metrics.score_image(m, ds.cache.masks[k], thresholds["seg"]) if h else blank
            for m, k, h in zip(maps, ds.rows, t["has_mask"])]
    return pd.concat([t, pd.DataFrame(rows, index=t.index)], axis=1)


def optimizer_for(model, loss, backbone_lr, head_lr, weight_decay, log_var_lr):
    backbone = list(model.unet.encoder.parameters())
    ids = {id(p) for p in backbone}
    return torch.optim.AdamW([
        dict(params=backbone, lr=backbone_lr),
        dict(params=[p for p in model.parameters() if id(p) not in ids], lr=head_lr),
        dict(params=list(loss.log_vars.values()), lr=log_var_lr, weight_decay=0.0),
    ], weight_decay=weight_decay)


def fit(model, loss, opt, sched, make_train, val_ds, cfg, run_seed, epochs, patience,
        accum, use_mixup, folder, note=""):
    """Train with early stopping on validation AUC. Resumes after a disconnect."""
    latest = os.path.join(folder, "latest.pt")
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=AMP)
    start, stale, best, history = 0, 0, None, []
    if os.path.exists(latest):
        s = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"])
        loss.load_state_dict(s["loss"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"])
        start, stale, best, history = s["epoch"] + 1, s["stale"], s["best"], s["history"]
        print(f"  {note} resumed at epoch {start + 1}")

    for epoch in range(start, epochs):
        if stale >= patience:
            break
        # Seeds depend on the epoch, so a resumed run sees the same batches.
        epoch_seed = run_seed * 1000 + epoch
        seed_all(epoch_seed)
        rng = np.random.default_rng(epoch_seed)
        t0, model_loader = time.time(), data.train_loader(make_train(epoch_seed), cfg, epoch_seed)
        model.train()
        opt.zero_grad(set_to_none=True)
        total, skipped, steps, sums, pending = 0.0, 0, len(model_loader), {}, False
        for i, b in enumerate(model_loader):
            b, mix = to_device(b), None
            inputs = b
            if use_mixup and rng.random() < cfg.mixup_prob:
                inputs, mix = mixup(b, cfg.mixup_alpha, rng)
            with autocast():
                pred = model(inputs["image"], inputs["meta"], inputs["density"])
            value, parts = loss(pred, b, mix)
            if torch.isfinite(value):
                scaler.scale(value / accum).backward()
                pending = True
                total += value.item()
                for k, v in parts.items():
                    sums[k] = sums.get(k, 0.0) + v.item()
            else:
                skipped += 1
            if pending and ((i + 1) % accum == 0 or i + 1 == steps):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                pending = False
        sched.step()
        if skipped == steps:
            raise RuntimeError(f"Every batch of epoch {epoch + 1} gave a non-finite loss")

        t, _ = predict(model, val_ds, cfg)
        auc = float(roc_auc_score(t["label"], t["prob"]))
        row = dict(epoch=epoch + 1, train_loss=total / (steps - skipped), val_auc=auc,
                   val_lesion_dice_at_0_5=t.attrs["dice_at_0.5"], skipped_batches=skipped,
                   seconds=time.time() - t0,
                   **{f"train_{k}": v / (steps - skipped) for k, v in sums.items()},
                   **{f"weight_{k}": v for k, v in loss.effective_weights().items()})
        history.append(row)
        if best is None or auc > best["auc"]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best, stale = dict(auc=auc, epoch=epoch + 1, state=state), 0
        else:
            stale += 1
        print(f"  {note} epoch {epoch + 1:3d} | loss {row['train_loss']:.3f} | val AUC {auc:.4f} "
              f"| val lesion Dice {row['val_lesion_dice_at_0_5']:.4f} | best {best['auc']:.4f} "
              f"| {row['seconds']:.0f}s", flush=True)
        if (epoch + 1) % cfg.save_every == 0:
            torch.save(dict(model=model.state_dict(), loss=loss.state_dict(), opt=opt.state_dict(),
                            sched=sched.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                            stale=stale, best=best, history=history), latest + ".tmp")
            os.replace(latest + ".tmp", latest)

    model.load_state_dict(best["state"])
    again, _ = predict(model, val_ds, cfg)
    auc = float(roc_auc_score(again["label"], again["prob"]))
    if abs(auc - best["auc"]) > 0.005:
        raise RuntimeError(f"Reloaded checkpoint gives AUC {auc:.4f}, training logged "
                           f"{best['auc']:.4f}. These must match before anything is reported.")
    return best, history


def finish(folder, best, history, thresholds, test_table, extra, state=None):
    """Write results, then the 'done' marker last."""
    pd.DataFrame(history).to_csv(os.path.join(folder, "history.csv"), index=False)
    test_table.to_csv(os.path.join(folder, "test_predictions.csv"), index=False)
    if state is not None:
        path = os.path.join(folder, "model.pt")
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)
    save_json(dict(best_epoch=best["epoch"], selection_auc=best["auc"], epochs_run=len(history),
                   seconds_per_epoch=float(np.median([h["seconds"] for h in history])),
                   thresholds=thresholds, **extra), os.path.join(folder, "done.json"))
    latest = os.path.join(folder, "latest.pt")
    if os.path.exists(latest):
        os.remove(latest)


def run_dir(out, variant, seed, fold):
    return os.path.join(out, "runs", variant, f"seed{seed}", f"fold{fold}")


def cosine(cfg, epochs):
    def f(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        return 0.5 * (1 + np.cos(np.pi * (epoch - cfg.warmup_epochs) / max(epochs - cfg.warmup_epochs, 1)))
    return f


def aux_weights(aux):
    """Negative-to-positive ratio per head, from training images only, capped at 10."""
    w = []
    for col in aux.T:
        pos, neg = (col == 1).sum(), (col == 0).sum()
        w.append(float(np.clip(neg / max(pos, 1), 0.1, 10)))
    return w


def run_fold(df, cache, splits, heads, variant, fold, seed, cfg, out):
    """Train on 'train', select on 'val', then score 'test' once."""
    folder = run_dir(out, variant, seed, fold)
    if os.path.exists(os.path.join(folder, "done.json")):
        return folder
    os.makedirs(folder, exist_ok=True)
    flags, s = VARIANTS[variant], splits[splits["fold"] == fold]
    part = {r: df[df["image_id"].isin(s.loc[s["role"] == r, "image_id"])].reset_index(drop=True)
            for r in ("train", "val", "test")}
    aux = {r: aux_columns(t, heads) for r, t in part.items()}
    make_train = lambda e: data.MammoDataset(part["train"], cache, aux["train"], augment_seed=e)
    val_ds = data.MammoDataset(part["val"], cache, aux["val"])
    test_ds = data.MammoDataset(part["test"], cache, aux["test"])

    run_seed = seed * 100 + fold
    seed_all(run_seed)
    model = MTBIRADSNet(cfg, heads, **flags).to(DEVICE)
    loss = MultiTaskLoss(cfg, aux_weights(aux["train"]), flags["multitask"], flags["density"]).to(DEVICE)
    opt = optimizer_for(model, loss, cfg.lr * cfg.backbone_lr_mult, cfg.lr, cfg.weight_decay,
                        cfg.log_var_lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine(cfg, cfg.epochs))
    best, history = fit(model, loss, opt, sched, make_train, val_ds, cfg, run_seed, cfg.epochs,
                        cfg.patience, cfg.accum_steps, True, folder,
                        note=f"{variant} seed {seed} fold {fold}")
    thresholds, _ = select_thresholds(model, val_ds, cfg)
    table = score(model, test_ds, cfg, thresholds, pool=f"fold{fold}")
    state = None
    if variant == PROPOSED:
        state = dict(state=best["state"], heads=heads, variant=variant, thresholds=thresholds)
    finish(folder, best, history, thresholds, table,
           dict(variant=variant, seed=seed, fold=fold, n_train=len(part["train"]),
                n_val=len(part["val"]), n_test=len(part["test"])), state)
    return folder


def load_model(path, cfg):
    s = torch.load(path, map_location="cpu", weights_only=False)
    c = copy.copy(cfg)
    c.encoder_weights = None
    model = MTBIRADSNet(c, s["heads"], **VARIANTS[s["variant"]])
    model.load_state_dict(s["state"])
    return model.to(DEVICE), s


# ------------------------------------------------------------------- CBIS-DDSM
def _cbis_dataset(table, cache, n_heads, augment_seed=None):
    aux = np.full((len(table), n_heads), IGNORE, np.int64)
    return data.MammoDataset(table, cache, aux, augment_seed)


def zero_shot(test, cache, source, cfg, out, name):
    """External testing with the thresholds frozen on INbreast."""
    folder = os.path.join(out, "cbis", "zero_shot", name)
    if os.path.exists(os.path.join(folder, "done.json")):
        return folder
    os.makedirs(folder, exist_ok=True)
    model, s = load_model(source, cfg)
    ds = _cbis_dataset(test, cache, len(s["heads"]))
    score(model, ds, cfg, s["thresholds"], pool="cbis_test").to_csv(
        os.path.join(folder, "test_predictions.csv"), index=False)
    save_json(dict(source=source, thresholds=s["thresholds"]), os.path.join(folder, "done.json"))
    return folder


def fine_tune(train, val, test, caches, source, seed, cfg, out):
    """Fine-tune on CBIS-DDSM training patients, select on 'val', score test once."""
    if set(train["patient_id"]) & set(val["patient_id"]) or \
            (set(train["patient_id"]) | set(val["patient_id"])) & set(test["patient_id"]):
        raise AssertionError("CBIS-DDSM patients cross the train, val and test sets")
    folder = os.path.join(out, "cbis", "fine_tuned", f"seed{seed}")
    if os.path.exists(os.path.join(folder, "done.json")):
        return folder
    os.makedirs(folder, exist_ok=True)
    seed_all(seed)
    model, s = load_model(source, cfg)
    h = len(s["heads"])
    make_train = lambda e: _cbis_dataset(train, caches["train"], h, augment_seed=e)
    val_ds, test_ds = _cbis_dataset(val, caches["train"], h), _cbis_dataset(test, caches["test"], h)
    loss = MultiTaskLoss(cfg, None, multitask=False, density=True).to(DEVICE)
    opt = optimizer_for(model, loss, cfg.ft_backbone_lr, cfg.ft_head_lr, cfg.ft_weight_decay,
                        cfg.log_var_lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0)
    best, history = fit(model, loss, opt, sched, make_train, val_ds, cfg, seed, cfg.ft_epochs,
                        cfg.ft_patience, cfg.ft_accum_steps, False, folder,
                        note=f"CBIS fine-tune seed {seed}")
    thresholds, _ = select_thresholds(model, val_ds, cfg)
    table = score(model, test_ds, cfg, thresholds, pool="cbis_test")
    finish(folder, best, history, thresholds, table,
           dict(seed=seed, source=source, n_train=len(train), n_val=len(val), n_test=len(test)))
    return folder


def free_space_gb(path):
    return shutil.disk_usage(path).free / 1e9
