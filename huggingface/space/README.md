---
title: MTBIRADSNet Mammogram Demo
emoji: 🩻
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
pinned: false
license: other
short_description: Mammogram scoring and lesion outlines, research only
models:
- __HF_USER__/mtbiradsnet
---

Interactive demo of [MTBIRADSNet](https://huggingface.co/__HF_USER__/mtbiradsnet).
Upload a mammogram, set the breast density and view, and see the model score and the
predicted lesion outline. Research use only, not for diagnosis.

The example images come from CBIS-DDSM (Sawyer-Lee et al., 2016, The Cancer Imaging
Archive, [doi:10.7937/K9/TCIA.2016.7O02S9CY](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY),
CC BY 3.0). They were resized and contrast-clipped.
