import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple

import torch
from PIL import Image


HF_MODEL_ID = "shunda012/vit-deepfake-detector"
HF_CACHE_DIR = Path("models/huggingface")

HF_TRAINING_INFO = {
    "model": HF_MODEL_ID,
    "architecture": "ViT image classifier with LoRA fine-tuning",
    "training_images": 12000,
    "train_images": 8400,
    "validation_images": 2401,
    "test_images": 1199,
    "reported_test_accuracy": 0.8532,
    "reported_test_f1": 0.8531,
    "source": "https://huggingface.co/shunda012/vit-deepfake-detector",
}


def _prepare_cache() -> None:
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = str(HF_CACHE_DIR.resolve())
    os.environ.setdefault("HF_HOME", cache_path)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


@lru_cache(maxsize=1)
def load_hf_model():
    _prepare_cache()
    from transformers import ViTForImageClassification, ViTImageProcessor

    try:
        processor = ViTImageProcessor.from_pretrained(
            HF_MODEL_ID, cache_dir=str(HF_CACHE_DIR), local_files_only=True
        )
        model = ViTForImageClassification.from_pretrained(
            HF_MODEL_ID, cache_dir=str(HF_CACHE_DIR), local_files_only=True
        )
    except OSError:
        processor = ViTImageProcessor.from_pretrained(HF_MODEL_ID, cache_dir=str(HF_CACHE_DIR))
        model = ViTForImageClassification.from_pretrained(HF_MODEL_ID, cache_dir=str(HF_CACHE_DIR))
    model.eval()
    return model, processor


def _normalize_label(label: str) -> str:
    value = label.lower()
    if "fake" in value or "deepfake" in value:
        return "fake"
    if "real" in value:
        return "real"
    return value


def predict_hf(image: Image.Image) -> Tuple[Dict[str, float], str]:
    model, processor = load_hf_model()
    inputs = processor(images=image.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0)

    scores = {"fake": 0.0, "real": 0.0}
    for idx, prob in enumerate(probs):
        raw_label = model.config.id2label.get(idx, str(idx))
        label = _normalize_label(raw_label)
        if label in scores:
            scores[label] = float(prob)

    predicted = max(scores, key=scores.get)
    note = (
        f"Hugging Face ViT prediction: {predicted.upper()} with {scores[predicted]:.1%} confidence. "
        f"Reported by its model card: trained on {HF_TRAINING_INFO['training_images']:,} images, "
        f"test accuracy about {HF_TRAINING_INFO['reported_test_accuracy']:.1%}."
    )
    return scores, note


def print_hf_training_info() -> None:
    info = HF_TRAINING_INFO
    print(f"Model: {info['model']}")
    print(f"Architecture: {info['architecture']}")
    print(f"Training data total: {info['training_images']:,} images")
    print(f"Train split: {info['train_images']:,} images")
    print(f"Validation split: {info['validation_images']:,} images")
    print(f"Test split: {info['test_images']:,} images")
    print(f"Reported test accuracy: {info['reported_test_accuracy']:.2%}")
    print(f"Reported test F1: {info['reported_test_f1']:.2%}")
    print(
        "Impact: compared with our few-hundred-image demo run, 12k images gives the model "
        "far more exposure to face variation, lighting, compression, and generator artifacts. "
        "That usually improves generalization, though it can still miss newer generators or "
        "images outside its training distribution."
    )
    print(f"Source: {info['source']}")


if __name__ == "__main__":
    print_hf_training_info()
    load_hf_model()
    print("Downloaded and cached the Hugging Face model.")
