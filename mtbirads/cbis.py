"""CBIS-DDSM loading (JPEG release with dicom_info.csv).

One sample is one mammogram. Rows of the case files are abnormalities, so rows
that describe the same patient, side and view are merged.
"""
import os

import cv2
import numpy as np
import pandas as pd

from .config import UNKNOWN_DENSITY
from .inbreast import to_uint8

CASE_FILES = {
    "train": ["mass_case_description_train_set.csv", "calc_case_description_train_set.csv"],
    "test": ["mass_case_description_test_set.csv", "calc_case_description_test_set.csv"],
}


def find_case_files(root):
    wanted = {f for files in CASE_FILES.values() for f in files}
    for folder, _, files in os.walk(root):
        if wanted <= set(files):
            return folder
    raise FileNotFoundError(f"The four CBIS-DDSM case files were not found together in {root}")


def index_series(root):
    """Map each series folder to all of its images. Nothing is overwritten."""
    index = {}
    for folder, _, files in os.walk(root):
        images = sorted(f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if images:
            index.setdefault(os.path.basename(folder), []).extend(
                os.path.join(folder, f) for f in images)
    return index


def _series(path_text, index):
    if pd.isna(path_text):
        return None
    for part in reversed(str(path_text).strip().replace("\\", "/").split("/")):
        if part in index:
            return part
    return None


def read_cases(csv_dir, index, split):
    rows, missing = [], 0
    for name in CASE_FILES[split]:
        t = pd.read_csv(os.path.join(csv_dir, name))
        t.columns = t.columns.str.strip().str.lower().str.replace(" ", "_")
        for _, r in t.iterrows():
            image = _series(r["image_file_path"], index)
            if image is None:
                missing += 1
                continue
            d = pd.to_numeric(r["breast_density"], errors="coerce")
            rows.append(dict(
                patient_id=str(r["patient_id"]).strip(),
                side=str(r["left_or_right_breast"]).strip().upper(),
                view=str(r["image_view"]).strip().upper(),
                image_series=image,
                roi_series=tuple(dict.fromkeys(s for s in (
                    _series(r["roi_mask_file_path"], index),
                    _series(r["cropped_image_file_path"], index)) if s)),
                malignant=int(str(r["pathology"]).strip().upper() == "MALIGNANT"),
                density=int(d) - 1 if d in (1, 2, 3, 4) else UNKNOWN_DENSITY))
    return rows, missing


def merge_images(rows):
    """One record per mammogram: any malignant finding makes it positive."""
    groups = {}
    for r in rows:
        groups.setdefault((r["patient_id"], r["side"], r["view"]), []).append(r)
    out = []
    for (patient, side, view), g in groups.items():
        densities = [r["density"] for r in g if r["density"] != UNKNOWN_DENSITY]
        out.append(dict(
            image_id=f"{patient}_{side}_{view}", patient_id=patient, side=side, view=view,
            image_series=g[0]["image_series"], rois=[r["roi_series"] for r in g],
            label=max(r["malignant"] for r in g), n_findings=len(g),
            density=int(np.median(densities)) if densities else UNKNOWN_DENSITY))
    return out


def build_cases(root):
    """Return (train, test, audit). Patients in both official sets leave training."""
    csv_dir = find_case_files(root)
    index = index_series(root)
    train_rows, miss_tr = read_cases(csv_dir, index, "train")
    test_rows, miss_te = read_cases(csv_dir, index, "test")
    test_patients = {r["patient_id"] for r in test_rows}
    shared = sorted({r["patient_id"] for r in train_rows} & test_patients)
    train = merge_images([r for r in train_rows if r["patient_id"] not in test_patients])
    test = merge_images(test_rows)
    audit = dict(
        train_findings=len(train_rows), test_findings=len(test_rows),
        rows_without_image=miss_tr + miss_te,
        patients_in_both_official_sets=len(shared), removed_from_training=shared,
        train_images=len(train), test_images=len(test),
        train_patients=len({c["patient_id"] for c in train}),
        test_patients=len({c["patient_id"] for c in test}),
        train_malignant=sum(c["label"] for c in train),
        test_malignant=sum(c["label"] for c in test))
    return train, test, audit, index


def looks_like_mask(gray):
    """True for a black-and-white image. JPEG noise near edges is tolerated.

    Mammogram crops have a spread of grey levels, so they fail the first test.
    """
    extreme = np.mean((gray <= 40) | (gray >= 215))
    return bool(extreme >= 0.98 and (gray >= 215).any() and (gray <= 40).mean() >= 0.3)


def shrink_mask(binary, size):
    """Downsample without losing small lesions."""
    area = cv2.resize(binary.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    out = area >= 0.5
    return (out if out.any() else area > 0).astype(np.uint8)


def load_case(case, index, size):
    """Return (image, mask or None, notes).

    The mask is None unless every finding on the image has a usable mask, so a
    partly annotated image is never scored as if the rest were lesion-free.
    """
    path = index[case["image_series"]][0]
    full = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if full is None:
        raise ValueError(f"Could not read {path}")
    image = cv2.resize(to_uint8(full), (size, size), interpolation=cv2.INTER_AREA)
    ratio = full.shape[1] / full.shape[0]
    mask, notes = np.zeros((size, size), np.uint8), []
    for series in case["rois"]:
        found = None
        for p in (p for s in series for p in index[s]):
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is None or not looks_like_mask(g):
                continue
            # A mask covers the whole mammogram, so it must have the same shape.
            if abs(g.shape[1] / g.shape[0] - ratio) / ratio > 0.05:
                notes.append("mask shape differs from mammogram")
                continue
            found = g > 127
            break
        if found is None:
            notes.append("no usable mask")
            return image, None, notes
        mask |= shrink_mask(found, size)
    return image, mask, notes
