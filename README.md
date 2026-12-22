# BI-RADS-Aware Hybrid Multi-Task Network for Breast Cancer Detection and Segmentation

**MTBIRADSNet** — a CNN + Vision Transformer hybrid with a BI-RADS density-aware FiLM prior, trained for joint breast-cancer classification and lesion segmentation on full-field digital mammography (FFDM).

> CNN + Transformer Backbone with Multi-Task Heads and BI-RADS Density-Based Prior Regularization
> Rajeev Ranjan Yadav (22030148) — under the guidance of Dr. Anil Kumar Soni, Guru Ghasidas Vishwavidyalaya (GGU), Bilaspur

---

## 1. Overview

Breast tissue density frequently masks malignant lesions on mammograms. MTBIRADSNet addresses this by combining:
- an **EfficientNet-B4** CNN encoder for local texture,
- a **Vision Transformer** branch for long-range context,
- a **BI-RADS density prior module** (Feature-wise Linear Modulation) that conditions the shared features on the ACR breast-density category,
- a **UNet-style decoder** for pixel-wise lesion segmentation, trained jointly with a classification head.

## 2. Key Results

These are the results of the original notebook, `Breast_Cancer_Detection_and_Segmentation_.ipynb`, and the ones the paper reports. Read them with the limitations below.

| Setting | AUC-ROC | Sensitivity | Specificity | Dice | IoU |
|---|---|---|---|---|---|
| Single-split (A5, INbreast) | 0.9040 | 0.9500 | 0.7619 | 0.3628 | 0.3234 |
| 5-fold CV (INbreast, mean ± SD) | 0.8234 ± 0.0338 | 0.7614 ± 0.1258 | 0.6429 ± 0.1570 | 0.2007 ± 0.0431 | 0.1720 ± 0.0320 |
| External — CBIS-DDSM (zero-shot) | 0.5760 | 0.5109 | 0.6449 | 0.0507 | 0.0363 |
| External — CBIS-DDSM (fine-tuned) | 0.7449 | 0.7029 | 0.6542 | 0.3674 | 0.2891 |

### Limitations of these results

- **Split by image.** INbreast images were split without patient identifiers, so images of one patient can be in both training and testing. This can raise the scores.
- **No independent internal test set.** The single-split result uses the same 83 images to choose the checkpoint, choose both thresholds and report the metrics. Cross-validation uses fixed thresholds of 0.50, but chooses each checkpoint on the fold it reports.
- **CBIS-DDSM thresholds were chosen on the test set.** This affects sensitivity, specificity, Dice and IoU in both CBIS-DDSM rows. The AUC values do not depend on a threshold.
- **CBIS-DDSM patient overlap was not checked.** The official mass and calcification sets were pooled without removing patients who appear in both training and testing.
- **CBIS-DDSM masks were not inspected.** The loading step can erase small lesions, so Dice and IoU there are uncertain.
- **Dice and IoU include lesion-free images.** An empty prediction on such an image scores 1.0, which raises the mean.
- **The ablation does not isolate density.** A1 to A3 also receive the density value, and A5 was trained longer, with MixUp and gradient clipping. Each variant was trained once.
- **Task weights were fixed.** The adaptive loss weights were defined but not passed to the optimiser.
- **Labels differ.** INbreast positives are BI-RADS 4 or higher. CBIS-DDSM positives are confirmed by pathology.

Full ablation study, statistical tests, and discussion are in the paper.

## 2a. Alternative pipeline (not used for the results above)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rajeev883/bi-rads-aware-hybrid-multi-task-network-for-breast-cancer-detection-and-segmentation/blob/main/MTBIRADSNet_corrected.ipynb)

`MTBIRADSNet_corrected.ipynb` runs the code in `mtbirads/`. It addresses the limitations above. It has been tested on synthetic data only and has produced no results on the real datasets.

| Topic | Original notebook | Alternative pipeline |
|---|---|---|
| INbreast split | By image | By patient, using the identifier in the DICOM file name. Saved in `splits.csv` |
| Checkpoint and thresholds | Chosen on the reported images | Chosen on separate patients. Each test fold is scored once |
| Spreadsheet rows without an image | Could load an unrelated mammogram | Dropped and listed |
| Loss weights | Never updated | Trained by the optimiser |
| MixUp | Images and malignancy label only | Images, masks, density, view and descriptor labels |
| Density | Also given to A1, A2 and A3 | Given only to A4 and A5 |
| Ablation recipe | A5 trained longer, with MixUp and clipping | One recipe, one split and the same seeds for all variants |
| Metadata input | Density, view and three constants | View only |
| Descriptor heads | Seven, with blank cells ignored | Only columns that have labels. A blank cell means the finding is absent |
| CBIS-DDSM masks | Percentile scaling could erase small lesions; crop and mask could be swapped | Mask identified by content, no percentile scaling |
| CBIS-DDSM samples | One per abnormality | One per mammogram. Patients in both official sets are removed from training |
| Dice and IoU | Empty prediction on a lesion-free image scored 1.0 | Lesion-containing images only. Flagged lesion-free images are reported separately |
| HD95 | All mask pixels, missed lesions skipped | Lesion borders. A missed lesion scores the image diagonal |
| Statistics | Wilcoxon test on five folds against one number | Patient bootstrap intervals and paired comparisons with Holm correction |

Tests run on synthetic data: `pip install -r requirements-colab.txt pytest openpyxl && pytest tests`.

## 3. Repository Structure

```
.
├── notebooks/
│   └── Q1PAPER__LATEST_CV_External.ipynb   # end-to-end: data prep, training, ablation, CV, external validation
├── docs/
│   └── Paper.docx                        # full write-up
├── results/
│   ├── figures/                             # exported PNGs (Fig 1-11 from Appendix B)
│   └── tables/                              # metrics as CSV (per-fold CV, ablation, external val)
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note:** raw datasets, full checkpoints, and bulk experiment outputs are **not** stored in this repository (see Section 5). Only the notebook, curated result tables/figures, and the paper are version-controlled.

## 4. Setup

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

The notebook was developed and run on Google Colab (GPU runtime). To reproduce:
1. Open `notebooks/Q1PAPER__LATEST_CV_External.ipynb` in Colab.
2. Mount your Google Drive and update `PROJECT_PATH` in Cell 1 to your own Drive folder.
3. Follow Section 5 below to obtain the datasets.

## 5. Data Access

This project uses two mammography datasets, neither of which is redistributed in this repo due to size and/or licensing:

- **INbreast** (primary training/validation set): request access via the [official INbreast dataset page](http://medicalresearch.inescporto.pt/breastresearch/index.php/Get_INbreast_Database). Place the extracted archive so that `AllDICOMs/`, `AllXML/`, and `INbreast.xls` are discoverable, as expected by Cell 7–9 of the notebook.
- **CBIS-DDSM** (external validation): publicly available from [The Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net/collection/cbis-ddsm/). Used with the official mass/calcification case-description CSVs to build a strict, non-overlapping 2,864/704 train/test split (see paper, Section 10.2).

## 6. Model Checkpoints

Trained weights (`.pth`) are **not** committed to git (GitHub's 100 MB per-file limit and general git-hygiene). Choose one of:
- Upload checkpoints to a [GitHub Release](https://docs.github.com/en/repositories/releasing-projects-on-github) for this repo and link them here, or
- Track large files with [Git LFS](https://git-lfs.com/), or
- Keep them on Google Drive and add a shareable link below.

| Checkpoint | Description | Link |
|---|---|---|
| `best_inbreast.pth` | Best single-split (A5) model | *add your Drive/Release link* |
| `cbis_ddsm_finetuned.pth` | CBIS-DDSM fine-tuned model | *add your Drive/Release link* |

## 7. Citation

If you use this code or build on this work, please cite:

```
@unpublished{yadav_mtbiradsnet,
  author = {Rajeev Ranjan Yadav},
  title  = {BI-RADS-Aware Hybrid Multi-Task Network for Breast Cancer Detection and Segmentation},
  note   = {Under the guidance of Dr. Anil Kumar Soni, Guru Ghasidas Vishwavidyalaya (GGU), Bilaspur},
  year   = {2026}
}
```

## 8. License

Add a `LICENSE` file (e.g., MIT for code) before making the repo public. Note: dataset licenses (INbreast, CBIS-DDSM) are separate and must be respected independently of your code license.
