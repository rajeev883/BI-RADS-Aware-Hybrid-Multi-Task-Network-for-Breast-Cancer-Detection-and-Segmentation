"""The steps the Colab notebook calls. Each one can be run again safely."""
import os
import shutil
import zipfile
from collections import Counter
from dataclasses import replace

import numpy as np
import pandas as pd

from . import cbis, data, engine, inbreast, splits
from .config import PROPOSED, VARIANTS, load_json, save_json


def unzip_once(zip_path, dest):
    marker = os.path.join(dest, ".unzipped")
    if not os.path.exists(marker):
        if not os.path.exists(zip_path):
            raise FileNotFoundError(f"{zip_path} is not there. Correct the path in the settings cell.")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(dest)
        open(marker, "w").close()
    return dest


def prepare_inbreast(zip_path, work, out, cfg):
    """Clean the table, freeze the splits and cache the images."""
    root = unzip_once(zip_path, os.path.join(work, "inbreast"))
    df, audit = inbreast.build_table(*inbreast.find_inbreast(root))
    audit["patient_check"] = inbreast.check_patient_ids(df)
    sp = splits.load_or_make_splits(df, os.path.join(out, "splits.csv"), cfg.n_folds, cfg.split_seed)
    names = Counter()

    def load(k):
        image, mask, found = inbreast.load_case(df.iloc[k], cfg.img_size)
        names.update(found)
        return image, mask

    audit_path = os.path.join(out, "audit_inbreast.json")
    cache = data.Cache.build(df["image_id"], load, cfg.img_size,
                             os.path.join(work, f"inbreast_{cfg.img_size}.npz"))
    if names:
        audit["annotation_names"] = dict(names)
    elif os.path.exists(audit_path):
        audit["annotation_names"] = load_json(audit_path).get("annotation_names", {})
    lesion = cache.masks.any((1, 2))
    audit["images_with_lesion_mask"] = int(lesion.sum())
    audit["positive_images_without_lesion_mask"] = int((~lesion & (df["label"] == 1).to_numpy()).sum())
    save_json(audit, audit_path)
    return df, cache, sp, audit


def prepare_cbis(zip_path, work, out, cfg):
    root = unzip_once(zip_path, os.path.join(work, "cbis"))
    train, test, audit, index = cbis.build_cases(root)
    tables, caches = {}, {}
    for name, cases in (("train", train), ("test", test)):
        notes = Counter()

        def load(k):
            image, mask, n = cbis.load_case(cases[k], index, cfg.img_size)
            notes.update(set(n))
            return image, mask

        caches[name] = data.Cache.build([c["image_id"] for c in cases], load, cfg.img_size,
                                        os.path.join(work, f"cbis_{name}_{cfg.img_size}.npz"))
        tables[name] = pd.DataFrame(cases).drop(columns=["rois", "image_series"])
        audit[f"{name}_images_with_mask"] = int(caches[name].has_mask.sum())
        if notes:
            audit[f"{name}_mask_problems"] = dict(notes)
    save_json(audit, os.path.join(out, "audit_cbis.json"))
    return tables, caches, audit


def trial_run(df, cache, sp, heads, cfg, work, n_seeds):
    """Two epochs of the full model on fold 0, to catch errors and measure speed."""
    folder = os.path.join(work, "trial")
    shutil.rmtree(folder, ignore_errors=True)
    d = engine.run_fold(df, cache, sp, heads, PROPOSED, 0, 0,
                        replace(cfg, epochs=2, save_every=1), folder)
    sec = load_json(os.path.join(d, "done.json"))["seconds_per_epoch"]
    shutil.rmtree(folder, ignore_errors=True)
    runs = len(VARIANTS) * cfg.n_folds
    one = sec * cfg.epochs * cfg.n_folds / 3600
    print(f"\nMeasured {sec:.0f} s per epoch on {engine.DEVICE.type}. Longest possible times, "
          f"if no run stops early:\n  {PROPOSED}, one seed: {one:.1f} h"
          f"\n  all variants, one seed: {sec * cfg.epochs * runs / 3600:.1f} h"
          f"\n  all variants, {n_seeds} seeds: {sec * cfg.epochs * runs * n_seeds / 3600:.1f} h")
    return sec


def train_all(df, cache, sp, heads, cfg, out, variants, seeds):
    todo = [(s, v, f) for s in seeds for v in variants for f in range(cfg.n_folds)]
    for k, (s, v, f) in enumerate(todo, 1):
        if engine.free_space_gb(out) < 2:
            raise RuntimeError("Less than 2 GB is free in the output folder. Free some space, "
                               "then run this cell again. Finished runs are kept.")
        print(f"[{k}/{len(todo)}] {v}, seed {s}, fold {f}")
        engine.run_fold(df, cache, sp, heads, v, f, s, cfg, out)


def source_model(out, seed, fold):
    path = os.path.join(engine.run_dir(out, PROPOSED, seed, fold), "model.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Train {PROPOSED}, seed {seed}, fold {fold} on INbreast first.")
    return path


def external(tables, caches, cfg, out, seed):
    """Zero-shot testing with each INbreast fold model of one seed."""
    for f in range(cfg.n_folds):
        engine.zero_shot(tables["test"], caches["test"], source_model(out, seed, f), cfg, out,
                         f"seed{seed}_fold{f}")


def fine_tune_all(tables, caches, cfg, out, seeds):
    """Start from fold 0 of the first seed. That choice is fixed, not picked by score."""
    source = source_model(out, seeds[0], 0)
    train, val = splits.patient_holdout(tables["train"], cfg.split_seed)
    pd.concat([train.assign(role="train"), val.assign(role="val"),
               tables["test"].assign(role="test")]).to_csv(
        os.path.join(out, "cbis_splits.csv"), index=False)
    for s in seeds:
        engine.fine_tune(train, val, tables["test"], caches, source, s, cfg, out)


def pick(ids, n, seed=0):
    """A fixed random sample, so examples are never chosen for looking good."""
    ids = list(ids)
    return list(np.random.default_rng(seed).permutation(ids)[:n])
