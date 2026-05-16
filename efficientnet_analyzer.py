from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn
from torchvision import models, transforms


HF_MODEL_ID = "Xicor9/efficientnet-b0-ffpp-c23"
WEIGHTS_FILE = "efficientnet_b0_ffpp_c23.pth"
CACHE_DIR = Path("models/efficientnet_ffpp")

EFFICIENTNET_TRAINING_INFO = {
    "model": HF_MODEL_ID,
    "architecture": "EfficientNet-B0 CNN fine-tuned for deepfake frame detection",
    "dataset": "FaceForensics++ C23",
    "manipulations": "DeepFake, FaceSwap, Face2Face, NeuralTextures",
    "epochs": 8,
    "reported_frame_auc": 0.933,
    "reported_frame_accuracy": 0.852,
    "reported_frame_f1": 0.843,
    "reported_video_accuracy": 0.88,
    "source": "https://huggingface.co/Xicor9/efficientnet-b0-ffpp-c23",
}


@lru_cache(maxsize=1)
def load_efficientnet_model():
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

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


PREPROCESS = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]
)


def predict_efficientnet(image: Image.Image) -> Tuple[Dict[str, float], str]:
    model = load_efficientnet_model()
    tensor = PREPROCESS(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0)

    # Model card label order: 0=real, 1=fake.
    scores = {"real": float(probs[0]), "fake": float(probs[1])}
    predicted = max(scores, key=scores.get)
    info = EFFICIENTNET_TRAINING_INFO
    note = (
        f"Pretrained EfficientNet-B0 CNN prediction: {predicted.upper()} "
        f"with {scores[predicted]:.1%} confidence. "
        f"Model card reports frame accuracy about {info['reported_frame_accuracy']:.1%} "
        f"on FaceForensics++ C23."
    )
    return scores, note


def print_efficientnet_training_info() -> None:
    info = EFFICIENTNET_TRAINING_INFO
    print(f"Model: {info['model']}")
    print(f"Architecture: {info['architecture']}")
    print(f"Dataset: {info['dataset']}")
    print(f"Manipulations: {info['manipulations']}")
    print(f"Epochs: {info['epochs']}")
    print(f"Frame AUC: {info['reported_frame_auc']:.3f}")
    print(f"Frame accuracy: {info['reported_frame_accuracy']:.3f}")
    print(f"Frame F1: {info['reported_frame_f1']:.3f}")
    print(f"Video accuracy: {info['reported_video_accuracy']:.2%}+")
    print(f"Source: {info['source']}")


if __name__ == "__main__":
    print_efficientnet_training_info()
    load_efficientnet_model()
    print("Downloaded and loaded the pretrained EfficientNet-B0 CNN.")
