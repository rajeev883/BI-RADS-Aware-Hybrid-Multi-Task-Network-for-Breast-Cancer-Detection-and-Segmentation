"""Publish the MTBIRADSNet weights and demo to Hugging Face.

    export HF_TOKEN=...            # a token with write access
    python huggingface/deploy.py   # add --dry-run to only build the folders

Creates or updates `<user>/mtbiradsnet` (model) and `<user>/mtbiradsnet-demo` (Space).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "model"))

import torch  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402
from huggingface_hub.errors import HfHubHTTPError  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from mtbiradsnet import DEFAULT_CONFIG, MTBIRADSNet  # noqa: E402

CHECKPOINT_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1jZYdBe_PuJCNCrEyb3u2sX8lzmmMt3p4&export=download&confirm=t"
)
PLACEHOLDER = "__HF_USER__"


def build(checkpoint: Path, user: str, out: Path) -> tuple[Path, Path]:
    """Write the two folders to upload, and check that the weights load."""
    shutil.rmtree(out, ignore_errors=True)
    ignore = shutil.ignore_patterns("__pycache__")
    model_dir = Path(shutil.copytree(HERE / "model", out / "model", ignore=ignore))
    space_dir = Path(shutil.copytree(HERE / "space", out / "space", ignore=ignore))
    shutil.copy(HERE / "model" / "mtbiradsnet.py", space_dir)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    save_file({k: v.contiguous() for k, v in state.items()}, model_dir / "model.safetensors",
              metadata={"format": "pt"})
    (model_dir / "config.json").write_text(json.dumps(DEFAULT_CONFIG, indent=2) + "\n")
    MTBIRADSNet.from_pretrained(str(model_dir))

    for path in [*model_dir.glob("*.md"), *space_dir.glob("*.md"), space_dir / "app.py"]:
        path.write_text(path.read_text(encoding="utf-8").replace(PLACEHOLDER, user), encoding="utf-8")
    return model_dir, space_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="default: download from Google Drive")
    parser.add_argument("--user", help="account or organisation; default: owner of the token")
    parser.add_argument("--hardware", default="zero-a10g",
                        help="zero-a10g is free for eligible accounts; cpu-basic needs a paid plan")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE / "build")
    args = parser.parse_args()

    api = HfApi()
    if not args.user and args.dry_run:
        parser.error("--dry-run needs --user")
    user = args.user or api.whoami()["name"]

    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = HERE / "best_hybrid_model.pth"
        if not checkpoint.exists():
            print("Downloading the checkpoint from Google Drive")
            torch.hub.download_url_to_file(CHECKPOINT_URL, str(checkpoint))

    model_dir, space_dir = build(checkpoint, user, args.out)
    print(f"Built {model_dir} and {space_dir}")
    if args.dry_run:
        return

    model_id, space_id = f"{user}/mtbiradsnet", f"{user}/mtbiradsnet-demo"
    api.create_repo(model_id, private=args.private, exist_ok=True)
    api.upload_folder(repo_id=model_id, folder_path=model_dir,
                      commit_message="Publish MTBIRADSNet weights")
    print(f"Model: https://huggingface.co/{model_id}")

    if args.private:
        weights = space_dir / "weights"
        weights.mkdir()
        for name in ("config.json", "model.safetensors"):
            shutil.copy(model_dir / name, weights)

    try:
        api.create_repo(space_id, repo_type="space", space_sdk="gradio",
                        space_hardware=args.hardware, private=args.private, exist_ok=True)
        api.upload_folder(repo_id=space_id, repo_type="space", folder_path=space_dir,
                          delete_patterns="weights/*", commit_message="Publish MTBIRADSNet demo")
    except HfHubHTTPError as err:
        sys.exit(f"The model is published, but the demo was refused: {err}\n"
                 "Free accounts need a verified email and an age of over 30 days for a "
                 "ZeroGPU Space. Otherwise a PRO plan is needed.")
    print(f"Demo: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
