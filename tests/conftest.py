import os
import plistlib
import sys

import cv2
import numpy as np
import pandas as pd
import pytest
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def write_dicom(path, pixels):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.2"
    meta.MediaStorageSOPInstanceUID = "1.2.3"
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = pixels.astype(np.uint16).tobytes()
    ds.save_as(str(path), enforce_file_format=True)


@pytest.fixture(scope="session")
def inbreast(tmp_path_factory):
    """40 patients in the INbreast layout, plus the kinds of row that caused trouble."""
    root = tmp_path_factory.mktemp("inb") / "INbreast Release"
    (root / "AllDICOMs").mkdir(parents=True)
    (root / "AllXML").mkdir()
    rng, rows, number = np.random.default_rng(0), [], 20586900
    for p in range(40):
        pid = f"{p + 0xabc000:016x}"
        for side, view in (("R", "CC"), ("L", "CC"), ("R", "ML"), ("L", "ML")):
            number += 7
            sick = p % 4 == 0 and side == "R"
            px = rng.integers(0, 400, (260, 200))
            rois = []
            if sick:
                px[100:140, 60:100] += 3000
                rois.append(dict(Name="Mass", Point_px=[
                    f"({x:f}, {y:f})" for x, y in ((60, 100), (99, 100), (99, 139), (60, 139))]))
            elif p % 3 == 0:
                rois.append(dict(Name="Calcification", Point_px=["(20.4, 30.2)"]))
            write_dicom(root / "AllDICOMs" / f"{number}_{pid}_MG_{side}_{view}_ANON.dcm", px)
            if rois:
                with open(root / "AllXML" / f"{number}.xml", "wb") as f:
                    plistlib.dump(dict(Images=[dict(ROIs=rois)]), f)
            rows.append({"File Name": number, "ACR": p % 4 + 1 if p != 5 else None,
                         "Bi-Rads": "4a" if sick else "2", "Mass ": "X" if sick else None,
                         "Micros": "X" if p % 3 == 0 else None, "Distortion": None})
    rows += [{"File Name": None, "ACR": None, "Bi-Rads": None},
             {"File Name": None, "ACR": 2, "Bi-Rads": 3}]
    # Real file is .xls; pandas picks the reader from the content, not the name.
    pd.DataFrame(rows).to_excel(root / "tmp.xlsx", index=False)
    os.rename(root / "tmp.xlsx", root / "INbreast.xls")
    return root.parent


@pytest.fixture(scope="session")
def cbis(tmp_path_factory):
    """CBIS-DDSM JPEG layout: crop and mask share a folder, in both name orders."""
    root = tmp_path_factory.mktemp("cbis") / "DATA"
    (root / "csv").mkdir(parents=True)
    rng, uid = np.random.default_rng(1), [0]

    def series(*images):
        uid[0] += 1
        folder = root / "jpeg" / f"1.3.6.{uid[0]}"
        folder.mkdir(parents=True)
        for k, im in enumerate(images):
            cv2.imwrite(str(folder / f"{k + 1}-{100 + k}.jpg"), im)
        return folder.name

    def table(name, patients, findings=1):
        rows = []
        for p in patients:
            for view in ("CC", "MLO"):
                full = rng.integers(20, 180, (400, 300)).astype(np.uint8)
                s_full = series(full)
                for a in range(findings):
                    mask = np.zeros((400, 300), np.uint8)
                    mask[50 + 60 * a:60 + 60 * a, 40:50] = 255      # 0.08% of the image
                    crop = rng.integers(60, 200, (40, 40)).astype(np.uint8)
                    pair = (mask, crop) if (p + a) % 2 else (crop, mask)
                    s = series(*pair)
                    stem = f"{name}_P_{p:05d}_LEFT_{view}"
                    rows.append({"patient_id": f"P_{p:05d}",
                                 "breast density" if "calc" in name else "breast_density": p % 5,
                                 "left or right breast": "LEFT", "image view": view,
                                 "abnormality id": a + 1,
                                 "pathology": ["BENIGN", "MALIGNANT", "BENIGN_WITHOUT_CALLBACK"][(p + a) % 3],
                                 "image file path": f"{stem}/1.9/{s_full}/000000.dcm",
                                 "cropped image file path": f"{stem}_{a + 1}/1.9/{s}/000000.dcm",
                                 "ROI mask file path": f"{stem}_{a + 1}/1.9/{s}/000001.dcm\n"})
        pd.DataFrame(rows).to_csv(root / "csv" / f"{name}.csv", index=False)

    table("mass_case_description_train_set", range(1, 13), findings=2)
    table("calc_case_description_train_set", range(10, 22))
    table("mass_case_description_test_set", range(30, 36))
    table("calc_case_description_test_set", [12, 36, 37, 38])     # patient 12 is also in training
    return root.parent
