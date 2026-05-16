import csv
import json
from pathlib import Path

import torch

from hf_analyzer import HF_TRAINING_INFO
from efficientnet_analyzer import EFFICIENTNET_TRAINING_INFO


OUTPUT_DIR = Path("outputs")


def _checkpoint_exists(name: str) -> bool:
    return (OUTPUT_DIR / name).exists()


def _local_checkpoint_summary(path: Path):
    if not path.exists():
        return {}
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return {
        "checkpoint": str(path),
        "model_name": checkpoint.get("model_name", ""),
        "image_size": checkpoint.get("image_size", ""),
        "labels": checkpoint.get("labels", {}),
        "config": checkpoint.get("config", {}),
    }


def build_registry():
    return [
        {
            "display_name": "Custom CNN",
            "type": "local_trained",
            "architecture": "3-block custom convolutional neural network",
            "checkpoint": "outputs/custom_cnn.pt",
            "checkpoint_exists": _checkpoint_exists("custom_cnn.pt"),
            "training_data": "saakshigupta/deepfake-detection-dataset-v3",
            "training_images_current_run": 205,
            "validation_images_current_run": 51,
            "test_images_current_run": 53,
            "details": _local_checkpoint_summary(OUTPUT_DIR / "custom_cnn.pt"),
        },
        {
            "display_name": "ResNet18",
            "type": "local_trained_transfer_learning",
            "architecture": "ImageNet-pretrained ResNet18 with frozen backbone and new 2-class head",
            "checkpoint": "outputs/resnet18.pt",
            "checkpoint_exists": _checkpoint_exists("resnet18.pt"),
            "training_data": "saakshigupta/deepfake-detection-dataset-v3",
            "training_images_current_run": 205,
            "validation_images_current_run": 51,
            "test_images_current_run": 53,
            "details": _local_checkpoint_summary(OUTPUT_DIR / "resnet18.pt"),
        },
        {
            "display_name": "Hugging Face ViT",
            "type": "pretrained_huggingface",
            "architecture": HF_TRAINING_INFO["architecture"],
            "checkpoint": "models/huggingface/",
            "checkpoint_exists": Path("models/huggingface").exists(),
            "training_data": "OpenRL/DeepFakeFace balanced subset",
            "training_images": HF_TRAINING_INFO["training_images"],
            "validation_images": HF_TRAINING_INFO["validation_images"],
            "test_images": HF_TRAINING_INFO["test_images"],
            "reported_test_accuracy": HF_TRAINING_INFO["reported_test_accuracy"],
            "source": HF_TRAINING_INFO["source"],
        },
        {
            "display_name": "Pretrained EfficientNet-B0 CNN",
            "type": "pretrained_huggingface_cnn",
            "architecture": EFFICIENTNET_TRAINING_INFO["architecture"],
            "checkpoint": "models/efficientnet_ffpp/efficientnet_b0_ffpp_c23.pth",
            "checkpoint_exists": Path("models/efficientnet_ffpp/efficientnet_b0_ffpp_c23.pth").exists(),
            "training_data": EFFICIENTNET_TRAINING_INFO["dataset"],
            "training_images": "video frames from FaceForensics++ C23",
            "validation_images": "",
            "test_images": "",
            "reported_validation_accuracy": EFFICIENTNET_TRAINING_INFO["reported_frame_accuracy"],
            "source": EFFICIENTNET_TRAINING_INFO["source"],
        },
    ]


def write_outputs(registry):
    OUTPUT_DIR.mkdir(exist_ok=True)
    with (OUTPUT_DIR / "model_registry.json").open("w") as f:
        json.dump(registry, f, indent=2)

    rows = []
    for item in registry:
        rows.append(
            {
                "display_name": item["display_name"],
                "type": item["type"],
                "architecture": item["architecture"],
                "checkpoint": item["checkpoint"],
                "checkpoint_exists": item["checkpoint_exists"],
                "training_data": item.get("training_data", ""),
                "training_images": item.get("training_images", item.get("training_images_current_run", "")),
                "validation_images": item.get("validation_images", item.get("validation_images_current_run", "")),
                "test_images": item.get("test_images", item.get("test_images_current_run", "")),
                "reported_accuracy": item.get(
                    "reported_test_accuracy", item.get("reported_validation_accuracy", "")
                ),
                "source": item.get("source", ""),
            }
        )

    with (OUTPUT_DIR / "model_registry.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    registry = build_registry()
    write_outputs(registry)
    print(f"Wrote {OUTPUT_DIR / 'model_registry.json'}")
    print(f"Wrote {OUTPUT_DIR / 'model_registry.csv'}")


if __name__ == "__main__":
    main()
