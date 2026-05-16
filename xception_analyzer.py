from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision import transforms

from models import XceptionCNN


HF_MODEL_ID = "RamadhanZome/deepfake-xception"
WEIGHTS_FILE = "best_xception.pth"
CACHE_DIR = Path("models/xception_hf")

XCEPTION_TRAINING_INFO = {
    "model": HF_MODEL_ID,
    "architecture": "Xception CNN with depthwise separable convolutions",
    "training_images": 100000,
    "train_fake": 50000,
    "train_real": 50000,
    "validation_images": 20000,
    "test_images": 20000,
    "reported_validation_accuracy": 0.9936,
    "dataset": "xhlulu/140k-real-and-fake-faces",
    "source": "https://huggingface.co/RamadhanZome/deepfake-xception",
}


@lru_cache(maxsize=1)
def load_xception_model() -> XceptionCNN:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = CACHE_DIR / WEIGHTS_FILE
    if not weights_path.exists():
        weights_path = Path(
            hf_hub_download(
                repo_id=HF_MODEL_ID,
                filename=WEIGHTS_FILE,
                local_dir=str(CACHE_DIR),
            )
        )

    model = XceptionCNN(num_classes=2)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


PREPROCESS = transforms.Compose(
    [
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ]
)


def predict_xception(image: Image.Image) -> Tuple[Dict[str, float], str]:
    model = load_xception_model()
    tensor = PREPROCESS(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0)
    scores = {"fake": float(probs[0]), "real": float(probs[1])}
    predicted = max(scores, key=scores.get)
    info = XCEPTION_TRAINING_INFO
    note = (
        f"Pretrained Xception CNN prediction: {predicted.upper()} with {scores[predicted]:.1%} confidence. "
        f"Model card reports training on {info['training_images']:,} balanced images "
        f"and validation accuracy about {info['reported_validation_accuracy']:.2%}."
    )
    return scores, note


def print_xception_training_info() -> None:
    info = XCEPTION_TRAINING_INFO
    print(f"Model: {info['model']}")
    print(f"Architecture: {info['architecture']}")
    print(f"Dataset: {info['dataset']}")
    print(f"Training images: {info['training_images']:,}")
    print(f"Training split: {info['train_fake']:,} fake + {info['train_real']:,} real")
    print(f"Validation images: {info['validation_images']:,}")
    print(f"Test images: {info['test_images']:,}")
    print(f"Reported validation accuracy: {info['reported_validation_accuracy']:.2%}")
    print(f"Source: {info['source']}")


if __name__ == "__main__":
    print_xception_training_info()
    load_xception_model()
    print("Downloaded and loaded the pretrained Xception CNN.")
