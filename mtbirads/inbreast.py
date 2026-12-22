"""INbreast loading: row cleaning, patient identifiers, labels and masks."""
import os
import plistlib
import re
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import pydicom

from .config import IGNORE, UNKNOWN_DENSITY

# INbreast DICOM names look like 50994327_cc9e66c5b31baab8_MG_L_ML_ANON.dcm:
# image number, anonymised patient identifier, modality, side, view.
DICOM_NAME = re.compile(r"^(\d+)_([0-9a-fA-F]+)_MG_([LR])_(CC|ML|MLO)_", re.IGNORECASE)

# Spreadsheet columns that mark a finding with "X" and leave it blank otherwise.
DESCRIPTOR_COLUMNS = {"mass": "Mass", "calcification": "Micros",
                      "distortion": "Distortion", "asymmetry": "Asymmetry"}


def find_inbreast(root):
    """Return (spreadsheet, DICOM folder, XML folder)."""
    for folder, dirs, files in os.walk(root):
        if "INbreast.xls" in files and "AllDICOMs" in dirs and "AllXML" in dirs:
            return (os.path.join(folder, "INbreast.xls"),
                    os.path.join(folder, "AllDICOMs"), os.path.join(folder, "AllXML"))
    raise FileNotFoundError(
        f"No folder under {root} holds INbreast.xls, AllDICOMs and AllXML together.")


def index_dicoms(dicom_dir):
    index = {}
    for name in sorted(os.listdir(dicom_dir)):
        m = DICOM_NAME.match(name)
        if not m:
            continue
        image_id = m.group(1)
        if image_id in index:
            raise ValueError(f"Two DICOM files share image number {image_id}")
        index[image_id] = dict(patient_id=m.group(2).lower(), side=m.group(3).upper(),
                               view="CC" if m.group(4).upper() == "CC" else "MLO",
                               path=os.path.join(dicom_dir, name))
    if not index:
        raise FileNotFoundError(f"No INbreast DICOM files recognised in {dicom_dir}")
    return index


def parse_birads(value):
    """'4a' -> 4. None when the cell holds no BI-RADS category."""
    m = re.match(r"^\s*([0-6])(?:\.0)?\s*[a-cA-C]?\s*$", str(value))
    return int(m.group(1)) if m else None


def _image_id(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return str(int(f)) if np.isfinite(f) and f > 0 else None


def build_table(xls_path, dicom_dir, xml_dir):
    """Return (one row per usable image, audit dictionary)."""
    raw = pd.read_excel(xls_path)
    raw.columns = raw.columns.astype(str).str.strip()
    index = index_dicoms(dicom_dir)

    present = {k: c for k, c in DESCRIPTOR_COLUMNS.items() if c in raw.columns}
    rows, dropped = [], []
    for i, r in raw.iterrows():
        image_id = _image_id(r.get("File Name"))
        birads = parse_birads(r.get("Bi-Rads"))
        reason = ("no image number" if image_id is None else
                  "no DICOM file" if image_id not in index else
                  "no BI-RADS category" if birads is None else None)
        if reason:
            dropped.append(dict(spreadsheet_row=int(i) + 2, file_name=str(r.get("File Name")),
                                reason=reason))
            continue
        info = index[image_id]
        acr = pd.to_numeric(r.get("ACR"), errors="coerce")
        known = acr in (1, 2, 3, 4)
        row = dict(image_id=image_id, patient_id=info["patient_id"], side=info["side"],
                   view=info["view"], dicom_path=info["path"],
                   xml_path=os.path.join(xml_dir, f"{image_id}.xml"),
                   birads=birads, label=int(birads >= 4),
                   density=int(acr) - 1 if known else UNKNOWN_DENSITY)
        for k, c in present.items():
            # A blank cell means the finding is absent, so it is a negative label.
            row[f"aux_{k}"] = int(pd.notna(r[c]) and str(r[c]).strip().upper()
                                  in ("X", "1", "1.0", "YES"))
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No usable INbreast rows were found")
    if df["image_id"].duplicated().any():
        dup = df.loc[df["image_id"].duplicated(), "image_id"].tolist()
        raise ValueError(f"Image numbers repeated in the spreadsheet: {dup}")

    # A head is only trained when its column has both positive and negative cases.
    heads = [k for k in present if df[f"aux_{k}"].nunique() == 2]
    per_patient = df.groupby("patient_id").size()
    audit = dict(
        spreadsheet_rows=len(raw), images=len(df), patients=int(per_patient.size),
        images_per_patient=per_patient.value_counts().sort_index().to_dict(),
        positive=int(df["label"].sum()), negative=int((df["label"] == 0).sum()),
        density_counts=df["density"].value_counts().sort_index().to_dict(),
        unknown_density=int((df["density"] == UNKNOWN_DENSITY).sum()),
        spreadsheet_columns=list(raw.columns), dropped_rows=dropped,
        descriptor_heads=heads,
        descriptor_positives={k: int(df[f"aux_{k}"].sum()) for k in present},
        missing_xml=int((~df["xml_path"].map(os.path.exists)).sum()))
    audit["images_per_patient"] = {str(k): int(v) for k, v in audit["images_per_patient"].items()}
    audit["density_counts"] = {str(k): int(v) for k, v in audit["density_counts"].items()}
    return df, audit


def check_patient_ids(df):
    """Stop when the file-name field does not behave like a patient identifier."""
    sizes = df.groupby("patient_id").size()
    if sizes.mean() < 2:
        raise ValueError(
            f"{len(df)} images map to {len(sizes)} identifiers. The second part of the DICOM "
            "name does not look like a patient identifier here, so no split was made.")
    clash = df.groupby("patient_id").apply(
        lambda g: g.groupby(["side", "view"]).size().max(), include_groups=False)
    return dict(patients=int(len(sizes)), max_images=int(sizes.max()),
                patients_with_repeated_view=int((clash > 1).sum()))


_POINT = re.compile(r"\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)")


def read_rois(xml_path):
    """Return [(name, N x 2 array of x, y)] from an INbreast annotation file."""
    if not os.path.exists(xml_path):
        return []
    with open(xml_path, "rb") as f:
        images = plistlib.load(f).get("Images", [])
    rois = []
    for image in images:
        for roi in image.get("ROIs", []):
            pts = [m.groups() for m in map(_POINT.search, roi.get("Point_px", [])) if m]
            if pts:
                rois.append((str(roi.get("Name", "")).strip(), np.array(pts, dtype=np.float64)))
    return rois


def draw_mask(rois, shape, size):
    """Draw at the target size, so a tiny lesion always keeps at least one pixel."""
    mask = np.zeros((size, size), np.uint8)
    scale = np.array([size / shape[1], size / shape[0]])
    for _, pts in rois:
        p = np.clip(np.floor(pts * scale), 0, size - 1).astype(np.int32)
        cv2.fillPoly(mask, [p.reshape(-1, 1, 2)], 1)
    return mask


def to_uint8(arr):
    """Per-image percentile scaling. Uses no statistics from other images."""
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, (1, 99))
    if hi <= lo:
        lo, hi = float(arr.min()), float(arr.max())
    arr = np.clip(arr, lo, hi)
    return ((arr - lo) / (hi - lo + 1e-6) * 255).astype(np.uint8)


def load_case(row, size):
    pixels = pydicom.dcmread(row["dicom_path"]).pixel_array
    rois = read_rois(row["xml_path"])
    image = cv2.resize(to_uint8(pixels), (size, size), interpolation=cv2.INTER_AREA)
    return image, draw_mask(rois, pixels.shape, size), Counter(n for n, _ in rois)


def aux_columns(df, heads):
    out = np.full((len(df), len(heads)), IGNORE, np.int64)
    for j, h in enumerate(heads):
        if f"aux_{h}" in df:
            out[:, j] = df[f"aux_{h}"].to_numpy()
    return out
