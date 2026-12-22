import warnings

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, roc_auc_score)

from mtbirads import cbis as C
from mtbirads import data, engine, inbreast as I, losses, metrics as M, report, splits as S
from mtbirads.config import Config, PROPOSED, UNKNOWN_DENSITY, VARIANTS, freeze_config
from mtbirads.model import MTBIRADSNet


def small(**k):
    base = dict(img_size=64, batch_size=4, epochs=2, encoder_weights=None, num_workers=0,
                save_every=1, ft_epochs=1, patience=5)
    return Config(**{**base, **k})


@pytest.fixture(scope="session")
def table(inbreast):
    return I.build_table(*I.find_inbreast(str(inbreast)))


@pytest.fixture(scope="session")
def cache(table):
    df = table[0]
    return data.Cache.build(df["image_id"], lambda k: I.load_case(df.iloc[k], 64)[:2], 64)


# ---------------------------------------------------------------- INbreast rows
def test_rows_without_image_are_dropped(table):
    df, audit = table
    assert len(df) == 160 and audit["spreadsheet_rows"] == 162
    assert [d["reason"] for d in audit["dropped_rows"]] == ["no image number"] * 2
    assert audit["patients"] == 40
    assert audit["unknown_density"] == 4 and (df["density"] == UNKNOWN_DENSITY).sum() == 4


def test_blank_descriptor_is_negative_and_constant_column_is_not_a_head(table):
    df, audit = table
    assert audit["descriptor_heads"] == ["mass", "calcification"]
    assert set(df["aux_mass"]) == {0, 1}


@pytest.mark.parametrize("raw,want", [("4a", 4), ("4", 4), (5, 5), (2.0, 2), ("6", 6),
                                      (None, None), (float("nan"), None), ("", None)])
def test_birads(raw, want):
    assert I.parse_birads(raw) == want


def test_single_point_lesion_survives(table, cache):
    df = table[0]
    row = df[(df["aux_calcification"] == 1) & (df["label"] == 0)].iloc[0]
    assert cache.masks[cache.pos[row["image_id"]]].sum() >= 1


# ----------------------------------------------------------------------- splits
def test_no_patient_crosses_roles(table):
    df = table[0]
    s = S.make_splits(df, 5, 42)
    for _, g in s.groupby("fold"):
        sets = [set(g.loc[g["role"] == r, "patient_id"]) for r in ("train", "val", "test")]
        assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        assert sum(map(len, sets)) == 40
    assert sorted(s.loc[s["role"] == "test", "image_id"]) == sorted(df["image_id"])


def test_leaky_split_is_rejected(table):
    s = S.make_splits(table[0], 5, 42)
    i = s.index[(s["fold"] == 0) & (s["role"] == "test")][0]
    s.loc[i, "role"] = "train"
    with pytest.raises(AssertionError):
        S.check_splits(s)


def test_frozen_split_is_reused_and_guarded(table, tmp_path):
    df, p = table[0], str(tmp_path / "splits.csv")
    a = S.load_or_make_splits(df, p, 5, 42)
    b = S.load_or_make_splits(df, p, 5, 42)
    assert a["role"].tolist() == b["role"].tolist()
    with pytest.raises(ValueError):
        S.load_or_make_splits(df.iloc[4:], p, 5, 42)


def test_changed_settings_are_refused(tmp_path):
    p = str(tmp_path / "config.json")
    freeze_config(small(), p)
    freeze_config(small(), p)
    with pytest.raises(ValueError):
        freeze_config(small(lr=1.0), p)


# -------------------------------------------------------------------- CBIS-DDSM
def test_cbis_cases(cbis):
    train, test, audit, index = C.build_cases(str(cbis))
    assert audit["removed_from_training"] == ["P_00012"]
    assert not {c["patient_id"] for c in train} & {c["patient_id"] for c in test}
    ids = [c["image_id"] for c in train]
    assert len(ids) == len(set(ids))
    # P_00010 is in the mass and the calcification file: one image, three findings.
    c = next(c for c in train if c["image_id"] == "P_00010_LEFT_CC")
    assert c["n_findings"] == 3 and c["label"] == 1
    assert next(c for c in test if c["patient_id"] == "P_00030")["density"] == UNKNOWN_DENSITY


def test_cbis_masks_are_found_and_small_lesions_kept(cbis):
    train, test, _, index = C.build_cases(str(cbis))
    for c in train + test:
        _, mask, notes = C.load_case(c, index, 64)
        assert mask is not None and not notes
        n, _ = cv2.connectedComponents(mask)
        assert 1 <= n - 1 <= c["n_findings"]


def test_crop_is_not_a_mask():
    rng = np.random.default_rng(0)
    assert not C.looks_like_mask(rng.integers(60, 200, (50, 50)).astype(np.uint8))
    assert not C.looks_like_mask(np.zeros((50, 50), np.uint8))


# ------------------------------------------------------------------------- loss
def fake(b=4, heads=2, lesions=True):
    m = torch.zeros(b, 1, 64, 64)
    if lesions:
        m[::2, :, 10:20, 10:20] = 1
    return dict(image=torch.randn(b, 3, 64, 64), mask=m, has_mask=torch.ones(b),
                label=torch.tensor([1, 0] * (b // 2)), density=torch.eye(5)[torch.arange(b) % 5],
                meta=torch.ones(b, 1), aux=torch.tensor([[1, 0], [0, 1]] * (b // 2))[:, :heads])


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_parameter_is_trained(variant):
    cfg, flags = small(), VARIANTS[variant]
    torch.manual_seed(0)
    net = MTBIRADSNet(cfg, ["mass", "calcification"], **flags)
    crit = losses.MultiTaskLoss(cfg, [2.0, 2.0], flags["multitask"], flags["density"])
    opt = engine.optimizer_for(net, crit, 1e-5, 1e-4, 1e-3, 1e-3)
    held = {id(p) for g in opt.param_groups for p in g["params"]}
    assert {id(p) for p in crit.log_vars.values()} <= held
    b = fake()
    value, _ = crit(net(b["image"], b["meta"], b["density"]), b)
    value.backward()
    names = [n for n, p in list(net.named_parameters()) + list(crit.named_parameters())
             if p.grad is None and "unet.encoder" not in n]
    assert not names
    before = {k: v.item() for k, v in crit.log_vars.items()}
    opt.step()
    assert all(v.item() != before[k] for k, v in crit.log_vars.items())
    assert ("density" in crit.log_vars) == flags["density"]
    assert ("aux" in crit.log_vars) == flags["multitask"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_density_reaches_only_density_variants(variant):
    cfg = small()
    torch.manual_seed(0)
    net = MTBIRADSNet(cfg, ["mass"], **VARIANTS[variant]).eval()
    b = fake()
    with torch.no_grad():
        p = net(b["image"], b["meta"], b["density"])["cls"]
        q = net(b["image"], b["meta"], b["density"].roll(1, 1))["cls"]
    assert torch.allclose(p, q) != VARIANTS[variant]["density"]


def test_mixup_covers_every_target():
    cfg = small()
    crit = losses.MultiTaskLoss(cfg, [2.0, 2.0])
    net = MTBIRADSNet(cfg, ["a", "b"]).eval()
    b = fake()
    inputs, mix = losses.mixup(b, 0.2, np.random.default_rng(3))
    assert torch.allclose(inputs["density"].sum(1), torch.ones(4))
    pred = net(inputs["image"], inputs["meta"], inputs["density"])
    _, a = crit(pred, b)
    _, o = crit(pred, mix[0])
    _, m = crit(pred, b, mix)
    assert set(m) == {"seg", "deep", "cls", "density", "aux"}
    for k in m:
        assert torch.isclose(m[k], mix[1] * a[k] + (1 - mix[1]) * o[k], atol=1e-5)


def test_images_without_mask_do_not_train_segmentation():
    crit, net, b = losses.MultiTaskLoss(small(), [2.0]), MTBIRADSNet(small(), ["a"]).eval(), fake(heads=1)
    b["has_mask"][:] = 0
    _, parts = crit(net(b["image"], b["meta"], b["density"]), b)
    assert "seg" not in parts and "deep" not in parts


# ---------------------------------------------------------------------- metrics
def random_table(n=80, seed=0):
    r = np.random.default_rng(seed)
    y = np.r_[np.ones(20), np.zeros(n - 20)].astype(int)
    d = np.where(y == 1, r.random(n), np.nan)
    return pd.DataFrame(dict(
        image_id=[str(i) for i in range(n)], patient_id=[f"p{i // 4}" for i in range(n)],
        label=y, prob=np.clip(0.3 * y + r.random(n) * 0.7, 0, 1), density=r.integers(0, 4, n),
        density_pred=r.integers(0, 4, n), cls_threshold=0.5, has_mask=True,
        lesion_px=(y * 50), pred_px=r.integers(0, 2, n) * 9, dice=d, iou=d, hd95=d, pool="fold0"))


def test_metrics_match_sklearn():
    t = random_table()
    m = {k: v[0] for k, v in M.run_metrics(t, np.ones((1, len(t)))).items()}
    y, p = t["label"], t["prob"]
    c = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, c).ravel()
    want = dict(auc_roc=roc_auc_score(y, p), auc_pr=average_precision_score(y, p), f1=f1_score(y, c),
                sensitivity=tp / (tp + fn), specificity=tn / (tn + fp), ppv=tp / (tp + fp),
                npv=tn / (tn + fn), accuracy=(tp + tn) / len(t),
                dice_lesion=t.loc[y == 1, "dice"].mean(),
                lesion_free_flagged=(t.loc[y == 0, "pred_px"] > 0).mean())
    for k, v in want.items():
        assert m[k] == pytest.approx(v), k


def test_weighted_metrics_equal_repeated_rows():
    t = random_table()
    w = np.random.default_rng(1).integers(0, 3, len(t))
    a = M.run_metrics(t, w[None].astype(float))
    r = t.loc[t.index.repeat(w)]
    b = M.run_metrics(r, np.ones((1, len(r))))
    for k in a:
        if k != "auc_pr":
            assert a[k][0] == pytest.approx(b[k][0]), k


def test_lesion_free_images_never_enter_dice():
    empty = np.zeros((32, 32), np.uint8)
    s = M.score_image(np.zeros((32, 32)), empty, 0.5)
    assert np.isnan(s["dice"]) and np.isnan(s["hd95"])


def test_missed_lesion_is_penalised():
    ref = np.zeros((30, 40), np.uint8)
    ref[5:9, 5:9] = 1
    s = M.score_image(np.zeros((30, 40)), ref, 0.5)
    assert s["dice"] == 0 and s["hd95"] == 50


def test_hd95_is_a_border_distance():
    a, b = np.zeros((60, 60), bool), np.zeros((60, 60), bool)
    a[10:40, 10:40], b[10:40, 14:44] = True, True
    assert M.hd95(a, b) == pytest.approx(4)


def test_thresholds():
    y, p = np.array([0, 0, 0, 1, 1]), np.array([.1, .2, .3, .7, .9])
    assert M.youden_threshold(y, p) == pytest.approx(0.5)
    ref = np.zeros((20, 20), np.uint8)
    ref[:5] = 1
    prob = np.where(ref > 0, 0.72, 0.31)
    t, edge = M.segmentation_threshold([prob], [ref])
    assert 0.31 < t <= 0.72 and not edge


def test_holm():
    assert M.holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


# ------------------------------------------------------------------- transforms
def test_augmentation_arguments_are_accepted():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", module="albumentations")
        warnings.filterwarnings("error", message=".*not valid for transform.*")
        tf = data.train_transforms(0)
        out = tf(image=np.full((64, 64), 90, np.uint8), mask=np.ones((64, 64), np.uint8))
    assert set(np.unique(out["mask"])) <= {0, 1}


# ------------------------------------------------------------------- end to end
def test_full_run(table, cache, cbis, tmp_path):
    df, audit = table
    cfg, out = small(), str(tmp_path / "out")
    heads = audit["descriptor_heads"]
    sp = S.load_or_make_splits(df, f"{out}/splits.csv", 5, 42)
    for v in ("A1_CNN_Only", PROPOSED):
        for f in range(5):
            engine.run_fold(df, cache, sp, heads, v, f, 42, cfg, out)
    r = report.build(out, 5, [42], draws=50)
    assert r["status"]["cv_runs_done"] == 10 and not r["status"]["complete"]
    assert set(r["cv"]["variant"]) == {"A1_CNN_Only", PROPOSED}
    assert len(r["comparisons"]) == 2 and len(r["density"]) == 4
    scored = pd.concat([pd.read_csv(f"{out}/runs/{PROPOSED}/seed42/fold{f}/test_predictions.csv")
                        for f in range(5)])
    assert len(scored) == 160 and scored["image_id"].is_unique
    w = pd.read_csv(f"{out}/runs/{PROPOSED}/seed42/fold0/history.csv").filter(like="weight_")
    assert (w.iloc[0] != w.iloc[-1]).all()

    train, test, _, index = C.build_cases(str(cbis))
    caches = {k: data.Cache.build([c["image_id"] for c in cs],
                                  lambda i, cs=cs: C.load_case(cs[i], index, 64)[:2], 64)
              for k, cs in (("train", train), ("test", test))}
    train, test = pd.DataFrame(train), pd.DataFrame(test)
    src = f"{out}/runs/{PROPOSED}/seed42/fold0/model.pt"
    engine.zero_shot(test, caches["test"], src, cfg, out, "seed42_fold0")
    val = train["patient_id"].isin(sorted(train["patient_id"].unique())[:6])
    engine.fine_tune(train[~val], train[val], test, caches, src, 42, cfg, out)
    r = report.build(out, 5, [42], draws=50)
    assert set(r["cbis"]["regime"]) == {"zero_shot", "fine_tuned"}
    with pytest.raises(AssertionError):
        engine.fine_tune(pd.concat([train, test]), train[val], test, caches, src, 43, cfg, out)


def test_resume_matches_uninterrupted_run(table, cache, tmp_path, monkeypatch):
    df, audit = table
    sp = S.make_splits(df, 5, 42)
    args = (df, cache, sp, audit["descriptor_heads"], PROPOSED, 0, 42)
    a = engine.run_fold(*args, small(epochs=3), str(tmp_path / "a"))
    real, calls = engine.seed_all, []

    def crash(seed):
        calls.append(seed)
        if len(calls) == 4:           # start of the third epoch
            raise KeyboardInterrupt
        real(seed)
    monkeypatch.setattr(engine, "seed_all", crash)
    with pytest.raises(KeyboardInterrupt):
        engine.run_fold(*args, small(epochs=3), str(tmp_path / "b"))
    monkeypatch.setattr(engine, "seed_all", real)
    b = engine.run_fold(*args, small(epochs=3), str(tmp_path / "b"))
    x, y = (pd.read_csv(f"{d}/test_predictions.csv") for d in (a, b))
    assert np.allclose(x["prob"], y["prob"], atol=1e-4)
