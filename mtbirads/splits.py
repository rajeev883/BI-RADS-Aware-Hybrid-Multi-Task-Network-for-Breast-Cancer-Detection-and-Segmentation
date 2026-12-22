"""Patient-grouped nested splits, frozen to disk."""
import os

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_splits(df, n_folds, seed):
    """Assign each image a role in every outer fold: train, val or test.

    test : outer fold, scored once.
    val  : one fifth of the remaining patients. Picks the checkpoint and thresholds.
    """
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    out = []
    for fold, (rest, test) in enumerate(outer.split(df, df["label"], df["patient_id"])):
        role = pd.Series("train", index=df.index)
        role.iloc[test] = "test"
        sub = df.iloc[rest]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1 + fold)
        _, val = next(inner.split(sub, sub["label"], sub["patient_id"]))
        role.iloc[rest[val]] = "val"
        out.append(pd.DataFrame(dict(fold=fold, image_id=df["image_id"].values,
                                     patient_id=df["patient_id"].values,
                                     label=df["label"].values, role=role.values)))
    splits = pd.concat(out, ignore_index=True)
    check_splits(splits)
    return splits


def check_splits(splits):
    for fold, g in splits.groupby("fold"):
        roles = g.groupby("patient_id")["role"].nunique()
        if (roles > 1).any():
            raise AssertionError(f"Fold {fold}: {int((roles > 1).sum())} patients cross roles")
        for role, r in g.groupby("role"):
            if r["label"].nunique() < 2:
                raise AssertionError(f"Fold {fold}: {role} set has only one class")
        if set(g["role"]) != {"train", "val", "test"}:
            raise AssertionError(f"Fold {fold}: a role is empty")
    tested = splits[splits["role"] == "test"]["image_id"]
    if tested.duplicated().any() or len(tested) != splits["image_id"].nunique():
        raise AssertionError("Each image must be tested in exactly one fold")


def load_or_make_splits(df, path, n_folds, seed):
    if os.path.exists(path):
        s = pd.read_csv(path, dtype={"image_id": str, "patient_id": str})
        check_splits(s)
        same = (dict(zip(s["image_id"], zip(s["patient_id"], s["label"]))) ==
                dict(zip(df["image_id"], zip(df["patient_id"], df["label"]))))
        if not same:
            raise ValueError(f"{path} was made from different data. Use a new output folder.")
        return s
    s = make_splits(df, n_folds, seed)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    s.to_csv(path, index=False)
    return s


def split_summary(splits):
    g = splits.groupby(["fold", "role"])
    return g.agg(images=("image_id", "size"), patients=("patient_id", "nunique"),
                 positive=("label", "sum")).reset_index()


def patient_holdout(df, seed, parts=7):
    """Hold out about one patient in `parts` for selection. Returns (train, val)."""
    folds = StratifiedGroupKFold(n_splits=parts, shuffle=True, random_state=seed)
    train, val = next(folds.split(df, df["label"], df["patient_id"]))
    return df.iloc[train].reset_index(drop=True), df.iloc[val].reset_index(drop=True)
