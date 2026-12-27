# MTBIRADSNet: Breast cancer detection and lesion segmentation in mammography

[![tests](https://github.com/rajeev883/BI-RADS-Aware-Hybrid-Multi-Task-Network-for-Breast-Cancer-Detection-and-Segmentation/actions/workflows/tests.yml/badge.svg)](https://github.com/rajeev883/BI-RADS-Aware-Hybrid-Multi-Task-Network-for-Breast-Cancer-Detection-and-Segmentation/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)

**[Try the live demo](https://huggingface.co/spaces/rajeev4300/mtbiradsnet-demo)** · **[Model and weights on Hugging Face](https://huggingface.co/rajeev4300/mtbiradsnet)**

MTBIRADSNet is a PyTorch network that reads a mammogram and does two jobs at once: it classifies the image as suspicious or not, and it outlines the lesion. It combines a CNN, a transformer and the breast density recorded by the radiologist.

The project covers the full path from DICOM files to external testing: data preparation, model design, a five-variant ablation study, five-fold cross-validation, and testing on a second dataset from a different imaging technology.

> Research code. Not a medical device and not for clinical use.

## At a glance

| | |
|---|---|
| **Problem** | Dense breast tissue can hide lesions, and most models treat detection and segmentation separately |
| **Model** | EfficientNet-B4 encoder, U-Net decoder, 4-layer transformer, FiLM density conditioning, gated classifier (32.1 M parameters) |
| **Data** | INbreast (412 rows, digital) for development; CBIS-DDSM (704 test rows, scanned film) for external testing |
| **Result** | AUC-ROC 0.8234 ± 0.0338 in cross-validation, 0.5760 on CBIS-DDSM without adaptation, 0.7449 after fine-tuning |
| **Main finding** | Performance drops sharply on a new dataset, so a single-split score on a small dataset is not enough evidence |
| **Stack** | PyTorch, segmentation-models-pytorch, Albumentations, pydicom, scikit-learn, pytest, GitHub Actions |

## Architecture

<img src="results/figures/architecture.png" alt="MTBIRADSNet architecture in seven steps, from the three-channel input to the lesion mask and the suspicion class" width="720">

1. **Input.** Each mammogram becomes three channels: raw, contrast-enhanced (CLAHE) and sharpened.
2. **Shared encoder and decoder.** EfficientNet-B4 extracts features, and a U-Net decoder turns them into a lesion mask.
3. **Transformer.** It relates distant regions of the breast that a CNN sees only locally.
4. **Density conditioning.** Feature-wise linear modulation (FiLM) scales and shifts the features according to the recorded ACR density.
5. **Gated fusion.** A learned gate weighs the CNN, transformer, descriptor and metadata features before classification.

Training used a multi-task loss (Tversky, boundary-weighted BCE, focal and label-smoothed cross-entropy), AdamW, mixed precision, gradient accumulation, MixUp and class-balanced sampling.

## Results

| Evaluation | AUC-ROC | Sensitivity | Specificity | Dice | IoU |
|---|---|---|---|---|---|
| INbreast, single development split (83 images) | 0.9040 | 0.9500 | 0.7619 | 0.3628 | 0.3234 |
| INbreast, 5-fold cross-validation (mean ± SD) | 0.8234 ± 0.0338 | 0.7614 ± 0.1258 | 0.6429 ± 0.1570 | 0.2007 ± 0.0431 | 0.1720 ± 0.0320 |
| CBIS-DDSM, no adaptation (704 rows) | 0.5760 | 0.5109 | 0.6449 | 0.0507 | 0.0363 |
| CBIS-DDSM, after fine-tuning (704 rows) | 0.7449 | 0.7029 | 0.6542 | 0.3674 | 0.2891 |

The cross-validation row is a better guide than the single split, but both are likely to be optimistic. See [Limitations](#limitations).

<img src="results/figures/cbis_ddsm.png" alt="AUC-ROC with confidence intervals and confusion matrices on CBIS-DDSM, before and after fine-tuning" width="760">

### Ablation study

| Variant | Transformer | Descriptor heads | Density branch | AUC-ROC | Dice |
|---|:-:|:-:|:-:|---|---|
| A1 | | | | 0.7976 | 0.3272 |
| A2 | ✓ | | | 0.8187 | 0.2698 |
| A3 | ✓ | ✓ | | 0.8226 | 0.3138 |
| A4 | ✓ | | ✓ | 0.8671 | 0.3358 |
| A5, full model | ✓ | ✓ | ✓ | **0.9040** | **0.3628** |

The full model scored highest, but the confidence intervals overlap and the 83 images include only 20 positive ones. The study suggests a benefit from combining the parts. It does not prove one.

The saved metrics, training histories and more figures are in [`results/`](results/README.md).

## Patient-level pipeline

An audit after the experiments found several weaknesses in the evaluation. The `mtbirads/` package is a rewrite that fixes them:

| Weakness in the original experiments | What the package does |
|---|---|
| Images were split without patient identifiers | Splits by patient and refuses a split that leaks |
| Checkpoints and thresholds were chosen on the reported images | Chooses them on separate patients and scores each test fold once |
| The loss weights were defined but never trained | Passes them to the optimiser |
| The ablation variants had different training recipes | Uses one recipe, one split and the same seeds for all variants |
| Dice counted an empty prediction on a lesion-free image as perfect | Scores lesion images only and reports false alarms separately |
| One mask-loading step could erase small lesions | Identifies masks by content and keeps small lesions |

**Status:** the package passes its tests on synthetic DICOM data. It has not been run on the real datasets, so none of the results above come from it.

## Quick start

```bash
git clone https://github.com/rajeev883/BI-RADS-Aware-Hybrid-Multi-Task-Network-for-Breast-Cancer-Detection-and-Segmentation.git
cd BI-RADS-Aware-Hybrid-Multi-Task-Network-for-Breast-Cancer-Detection-and-Segmentation
pip install -r requirements-dev.txt
pytest tests        # synthetic data, no download or GPU needed; takes several minutes
```

Run the network on a random input:

```python
import torch
from mtbirads.config import Config
from mtbirads.model import MTBIRADSNet

cfg = Config(encoder_weights=None)              # "imagenet" downloads the encoder weights
model = MTBIRADSNet(cfg, aux_heads=["mass", "micros"]).eval()

image   = torch.randn(1, 3, 512, 512)           # raw, CLAHE and sharpened channels
view    = torch.tensor([[1.0]])                 # view metadata
density = torch.eye(5)[[2]]                     # one-hot ACR category (slot 5 = not recorded)

with torch.no_grad():
    out = model(image, view, density)

print({k: tuple(v.shape) for k, v in out.items()})
```

This prints the shape of each output: `seg` is the lesion mask, `cls` the suspicion class, `density` the ACR category and `aux` the descriptor heads.

### Notebooks

| Notebook | Purpose |
|---|---|
| [`original_experiments.ipynb`](notebooks/original_experiments.ipynb) | Produced every result above. It is about 20 MB, so GitHub may not preview it. [Open in Colab](https://colab.research.google.com/github/rajeev883/bi-rads-aware-hybrid-multi-task-network-for-breast-cancer-detection-and-segmentation/blob/main/notebooks/original_experiments.ipynb) |
| [`patient_level_pipeline.ipynb`](notebooks/patient_level_pipeline.ipynb) | Runs the `mtbirads/` package on the real datasets. [Open in Colab](https://colab.research.google.com/github/rajeev883/bi-rads-aware-hybrid-multi-task-network-for-breast-cancer-detection-and-segmentation/blob/main/notebooks/patient_level_pipeline.ipynb) |

Both expect a Colab GPU and the dataset archives in your Google Drive. The paths are set in the first cells.

## Repository structure

```
├── mtbirads/          Python package: data, splits, model, losses, training, metrics, reports
├── tests/             40 tests on synthetic DICOM data
├── notebooks/         Original experiments (.ipynb and .py export) and the patient-level pipeline
├── results/           Saved metrics, training histories and figures
├── requirements.txt          Original notebook
├── requirements-colab.txt    Patient-level notebook on Colab
└── requirements-dev.txt      Package and tests on your own machine
```

## Data

The datasets are not included. Request or download them from their providers and follow their terms.

- **INbreast:** Moreira et al., *Academic Radiology*, 2012. Request access from the authors.
- **CBIS-DDSM:** [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/cbis-ddsm/).

## Trained model

The full model (A5) is on [Hugging Face](https://huggingface.co/rajeev4300/mtbiradsnet), with inference code and a model card. You can also upload a mammogram in the [demo](https://huggingface.co/spaces/rajeev4300/mtbiradsnet-demo). These are the original weights, so they use the network from the original notebook and do not load into `mtbirads/`. On images from another source, this model is close to chance (AUC-ROC 0.5760).

## Limitations

- **Patient overlap is possible.** INbreast was split by image, so images of one patient can be in both training and testing. This can raise the scores.
- **There is no independent internal test set.** The 83 development images were also used to choose the checkpoint and both thresholds. In cross-validation, each checkpoint was chosen on the fold it reports.
- **CBIS-DDSM thresholds were chosen on the test rows.** This affects sensitivity, specificity, Dice and IoU there. It does not affect AUC-ROC.
- **CBIS-DDSM was not fully checked.** Patients in both the official training and test sets were not removed, and the masks were not inspected. The mask-loading step can erase small lesions.
- **Dice and IoU include lesion-free images.** An empty prediction on such an image scores 1.0, which raises the mean.
- **The ablation does not isolate density.** A1 to A3 also received the density value. A5 had a higher epoch limit (80 instead of 50), MixUp and gradient clipping. Each variant was trained once.
- **Density prediction did not work.** The density head reached an accuracy of 0.3133, below the rate from always guessing the most common class.
- **The task weights were fixed.** The adaptive loss weights were never passed to the optimiser.
- **The labels differ.** A positive INbreast image is BI-RADS 4 or higher. A positive CBIS-DDSM case is confirmed by pathology.

## Author

**Rajeev Ranjan Yadav**, Guru Ghasidas Vishwavidyalaya, Bilaspur, India. Supervised by Dr. Anil Kumar Soni.
GitHub: [@rajeev883](https://github.com/rajeev883)

```bibtex
@unpublished{yadav_mtbiradsnet,
  author = {Rajeev Ranjan Yadav},
  title  = {BI-RADS-Aware Hybrid Multi-Task Network for Breast Cancer Detection and Segmentation},
  note   = {Guru Ghasidas Vishwavidyalaya, Bilaspur. Supervised by Dr. Anil Kumar Soni},
  year   = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The trained weights are for [research use only](https://huggingface.co/rajeev4300/mtbiradsnet/blob/main/LICENSE.md). The MIT License does not cover INbreast or CBIS-DDSM, or mammograms from them shown in the notebooks. Those keep their own terms.
