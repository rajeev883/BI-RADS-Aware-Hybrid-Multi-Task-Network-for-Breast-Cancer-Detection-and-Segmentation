"""Gradio demo for MTBIRADSNet. Research use only."""
import os
import traceback

import cv2
import gradio as gr
import numpy as np
import torch

from mtbiradsnet import MTBIRADSNet, load_image, predict

try:  # Present on Hugging Face ZeroGPU, which lends a GPU for each call.
    import spaces

    gpu = spaces.GPU(duration=30)
except ImportError:
    def gpu(fn):
        return fn

HERE = os.path.dirname(os.path.abspath(__file__))
# A private demo carries its own copy of the weights, because it cannot read a private model page.
BUNDLED = os.path.join(HERE, "weights")
MODEL_ID = os.environ.get("MODEL_ID") or (
    BUNDLED if os.path.isdir(BUNDLED) else "__HF_USER__/mtbiradsnet"
)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = MTBIRADSNet.from_pretrained(MODEL_ID, device=DEVICE)
# Visitors who are not signed in get little GPU time, and one image takes about a second on CPU.
cpu_model = MTBIRADSNet.from_pretrained(MODEL_ID) if DEVICE == "cuda" else model

DENSITY = [("1 - almost entirely fatty", 1), ("2 - scattered", 2),
           ("3 - heterogeneously dense", 3), ("4 - extremely dense", 4)]


@gpu
def run_on_gpu(*args):
    return predict(model, *args)


def run_model(*args):
    if DEVICE == "cuda":
        try:
            return run_on_gpu(*args)
        except ValueError:
            raise
        except Exception as err:  # Usually the visitor's GPU quota.
            print(f"GPU call failed, using CPU: {type(err).__name__}: {err}")
    return predict(cpu_model, *args)


def draw(result):
    """Outline the predicted lesion and tint the lesion score map."""
    base = cv2.cvtColor(result.grey, cv2.COLOR_GRAY2RGB)
    outline = base.copy()
    contours, _ = cv2.findContours(
        result.lesion_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(outline, contours, -1, (255, 60, 60), 2)

    colour = cv2.applyColorMap(
        (result.lesion_probability * 255).astype(np.uint8), cv2.COLORMAP_INFERNO
    )[..., ::-1]
    alpha = result.lesion_probability[..., None] * 0.7
    heat = (base * (1 - alpha) + colour * alpha).astype(np.uint8)
    return outline, heat


def analyse(path, density, view, cls_threshold, seg_threshold):
    if not path:
        raise gr.Error("Upload a mammogram first.")
    try:
        image = load_image(path)
        result = run_model(image, density, view, cls_threshold, seg_threshold)
    except ValueError as err:
        raise gr.Error(str(err))
    except Exception as err:
        traceback.print_exc()  # Shown in the Space logs.
        raise gr.Error("Something went wrong while analysing this image. Please try again.") from err

    outline, heat = draw(result)
    p = result.probability
    verdict = "above" if result.suspicious else "below"
    share = result.lesion_mask.mean() * 100
    region = (f"The outlined region covers {share:.1f}% of the image."
              if result.lesion_mask.any() else "No region passed the outline threshold.")
    summary = (f"### Model score: {p:.2f}\n"
               f"This is **{verdict}** the decision threshold of {cls_threshold:.2f}. {region}\n\n"
               "The score is not a calibrated probability of cancer.")
    return summary, outline, heat


with gr.Blocks(title="MTBIRADSNet demo") as demo:
    gr.Markdown(
        "# MTBIRADSNet: mammogram classification and lesion segmentation\n"
        "A CNN and transformer hybrid that takes breast density as an input. "
        "It scores a mammogram for suspicious findings (BI-RADS 4 or higher) and outlines "
        "the region it responds to.\n\n"
        "**Research demo only. Not for diagnosis.** Do not upload images that identify a patient."
    )
    with gr.Row():
        with gr.Column():
            file = gr.File(label="Mammogram (DICOM, PNG or JPEG)", type="filepath",
                           file_types=[".dcm", ".dicom", ".png", ".jpg", ".jpeg"])
            density = gr.Dropdown(DENSITY, value=2, label="ACR breast density")
            view = gr.Radio(["CC", "MLO"], value="CC", label="View")
            with gr.Accordion("Thresholds", open=False):
                cls_t = gr.Slider(0, 1, value=model.config["cls_threshold"], step=0.0001,
                                  label="Decision threshold")
                seg_t = gr.Slider(0.05, 0.95, value=model.config["seg_threshold"], step=0.05,
                                  label="Lesion outline threshold")
            button = gr.Button("Analyse", variant="primary")
        with gr.Column():
            summary = gr.Markdown()
            with gr.Row():
                outline = gr.Image(label="Predicted lesion outline", format="png")
                heat = gr.Image(label="Lesion score map", format="png")

    inputs = [file, density, view, cls_t, seg_t]
    button.click(analyse, inputs, [summary, outline, heat], api_name="analyse")
    gr.Examples(
        [[os.path.join(HERE, "examples", "cbis_P_01694_right_cc.png"), 3, "CC"],
         [os.path.join(HERE, "examples", "cbis_P_01239_right_cc.png"), 4, "CC"]],
        inputs=[file, density, view],
        example_labels=["CBIS-DDSM P_01694, malignant", "CBIS-DDSM P_01239, benign"],
    )
    gr.Markdown(
        "**What to expect.** The model was trained on INbreast, which holds digital "
        "mammograms. The two examples are scanned film from CBIS-DDSM, a different source, "
        "where the model scored an AUC of only 0.576 without fine-tuning. Expect mistakes on them.\n\n"
        "[Model card](https://huggingface.co/__HF_USER__/mtbiradsnet) · "
        "[Code](https://github.com/rajeev883/BI-RADS-Aware-Hybrid-Multi-Task-Network-for-Breast-Cancer-Detection-and-Segmentation)\n\n"
        "Example images: Sawyer-Lee et al. (2016), CBIS-DDSM, The Cancer Imaging Archive, "
        "[doi:10.7937/K9/TCIA.2016.7O02S9CY](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY), "
        "CC BY 3.0, resized and contrast-clipped."
    )

if __name__ == "__main__":
    demo.launch()
