---
license: other
license_name: research-use-only
license_link: LICENSE.md
language: en
pipeline_tag: image-segmentation
tags:
- medical-imaging
- mammography
- breast-cancer
- multi-task-learning
- pytorch
- efficientnet
- transformer
---

# MTBIRADSNet

MTBIRADSNet reads a mammogram and does two things at once: it scores the image for
suspicious findings (BI-RADS 4 or higher) and marks the lesion region. It combines an
EfficientNet-B4 U-Net with a four-layer transformer, and takes the breast density
category as an input that adjusts the image features.

**Try it:** [live demo](https://huggingface.co/spaces/__HF_USER__/mtbiradsnet-demo) ·
**Code:** [GitHub](https://github.com/rajeev883/BI-RADS-Aware-Hybrid-Multi-Task-Network-for-Breast-Cancer-Detection-and-Segmentation)

> **Research use only.** This is not a medical device and must not be used for diagnosis,
> screening or treatment decisions.

## Use it

```bash
pip install huggingface_hub
hf download __HF_USER__/mtbiradsnet --local-dir mtbiradsnet
cd mtbiradsnet && pip install -r requirements.txt
```

```python
from mtbiradsnet import MTBIRADSNet, load_image, predict

model = MTBIRADSNet.from_pretrained(".")
result = predict(model, load_image("mammogram.dcm"), density=2, view="MLO")

result.probability         # model score, 0 to 1, not calibrated
result.lesion_mask         # 512 x 512 boolean mask
```

The model needs the ACR breast density (1 to 4) and the view (`CC` or `MLO`). `load_image`
reads DICOM, PNG and JPEG, and `predict` applies the same preprocessing as training.

## Results

These weights are the full model (A5) trained on INbreast. The first and third rows
describe this checkpoint. The other two describe separate checkpoints that are not released here.

| Setting | AUC-ROC | Sensitivity | Specificity | Dice |
|---|---|---|---|---|
| INbreast, 83 development images | 0.9040 | 0.9500 | 0.7619 | 0.3628 |
| INbreast, 5-fold cross-validation, mean ± SD | 0.8234 ± 0.0338 | 0.7614 ± 0.1258 | 0.6429 ± 0.1570 | 0.2007 ± 0.0431 |
| CBIS-DDSM, 704 images, no fine-tuning | 0.5760 | 0.5109 | 0.6449 | 0.0507 |
| CBIS-DDSM, 704 images, after fine-tuning | 0.7449 | 0.7029 | 0.6542 | 0.3674 |

**On data from another source this checkpoint is close to chance** (AUC 0.576). Treat the
0.904 as an optimistic figure, for the reasons below.

## Limitations

- The 83 INbreast images were also used to choose the checkpoint and both thresholds, so
  they are not an independent test set.
- INbreast was split by image, not by patient. Images of one patient can be in both
  training and development data, which can raise the scores.
- Cross-validation chose each checkpoint on the fold it reports.
- CBIS-DDSM thresholds were chosen on its test images. AUC does not depend on a threshold.
- Mean Dice counts an empty prediction on a lesion-free image as 1.0, which raises it.
- INbreast positives are BI-RADS 4 or higher, not biopsy results.
- INbreast is small. The notebook used 412 cases, 101 of them positive.
- The density and descriptor outputs should not be used. Density accuracy was 0.31 on the
  development images, and the descriptor outputs were not evaluated.

## Training

| | |
|---|---|
| Data | INbreast full-field digital mammograms, 80/20 split stratified by label |
| Input | 512 x 512, three channels: percentile-clipped image, CLAHE, sharpened |
| Parameters | 32.1 million |
| Losses | Tversky, BCE and boundary (mask); label-smoothed cross-entropy (score); auxiliary density and descriptor losses |
| Thresholds | 0.5391 for the score, 0.80 for the mask |

## Checks on this release

The weights load with no missing or unexpected keys, and this code gives outputs identical
to the original notebook's network on the same input. Running it on eight images cropped
from the notebook's saved figures gave masks close to the ones shown there (Dice 0.84 to 0.98).
The reported metrics were not recomputed with this code.

## Citation

```bibtex
@unpublished{yadav_mtbiradsnet,
  author = {Rajeev Ranjan Yadav},
  title  = {BI-RADS-Aware Hybrid Multi-Task Network for Breast Cancer Detection and Segmentation},
  note   = {Under the guidance of Dr. Anil Kumar Soni, Guru Ghasidas Vishwavidyalaya (GGU), Bilaspur},
  year   = {2026}
}
```

Training data: Moreira et al., "INbreast: toward a full-field digital mammographic database",
Academic Radiology, 2012. The dataset is not included and has its own terms.
