# Hugging Face release

| Path | What it is |
|---|---|
| `model/` | Model card, inference code and requirements for the model page |
| `space/` | Gradio demo |
| `deploy.py` | Converts the checkpoint to safetensors and publishes both |
| `publish_in_colab.ipynb` | Runs `deploy.py` in Google Colab |

Publish or update both pages, on any machine or in Colab:

```bash
pip install -r huggingface/model/requirements.txt
export HF_TOKEN=...   # huggingface.co/settings/tokens, write access
python huggingface/deploy.py
```

Run the demo locally:

```bash
pip install -r huggingface/space/requirements.txt gradio==6.34.0
python huggingface/deploy.py --dry-run --user local
MODEL_ID=huggingface/build/model python huggingface/build/space/app.py
```
