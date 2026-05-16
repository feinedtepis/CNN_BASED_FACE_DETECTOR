import io
import os
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import Dataset, Subset, random_split
from torchvision.datasets import ImageFolder
from torchvision import transforms


DATASET_REPO = "saakshigupta/deepfake-detection-dataset-v3"
TRAIN_FILE = "data/train-00000-of-00001.parquet"
TEST_FILE = "data/test-00000-of-00001.parquet"
LABELS = {0: "fake", 1: "real"}


def _require_parquet_engine() -> None:
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "This dataset is stored as parquet. Install the one required extra "
            "dependency with: python -m pip install pyarrow"
        ) from exc


def download_parquet_files(data_dir: str = "data/raw") -> Dict[str, str]:
    """Download the modest HF parquet shards into a local cache."""
    _require_parquet_engine()
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    return {
        "train": hf_hub_download(
            repo_id=DATASET_REPO,
            filename=TRAIN_FILE,
            repo_type="dataset",
            local_dir=data_dir,
        ),
        "test": hf_hub_download(
            repo_id=DATASET_REPO,
            filename=TEST_FILE,
            repo_type="dataset",
            local_dir=data_dir,
        ),
    }


def image_from_parquet_cell(cell) -> Image.Image:
    """Decode Hugging Face image cells stored as bytes/path dicts."""
    if isinstance(cell, Image.Image):
        return cell.convert("RGB")
    if isinstance(cell, dict):
        if cell.get("bytes") is not None:
            return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        if cell.get("path"):
            return Image.open(cell["path"]).convert("RGB")
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell)).convert("RGB")
    raise TypeError(f"Unsupported image cell type: {type(cell)!r}")


class DeepfakeParquetDataset(Dataset):
    def __init__(self, parquet_paths: List[str], transform=None, max_samples: int = 0):
        frames = [pd.read_parquet(path, columns=["image", "label"]) for path in parquet_paths]
        frame = pd.concat(frames, ignore_index=True)

        # Keep the subset balanced so tiny training runs do not collapse into one class.
        if max_samples and max_samples < len(frame):
            per_class = max(1, max_samples // 2)
            parts = []
            for label in sorted(frame["label"].unique()):
                part = frame[frame["label"] == label].sample(
                    n=min(per_class, int((frame["label"] == label).sum())),
                    random_state=42,
                )
                parts.append(part)
            frame = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=42)

        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.frame.iloc[idx]
        image = image_from_parquet_cell(row["image"])
        label = int(row["label"])
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_transforms(image_size: int = 128):
    train_tfms = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tfms = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tfms, eval_tfms


def make_datasets(
    data_dir: str = "data/raw",
    image_size: int = 128,
    max_samples: int = 0,
    val_fraction: float = 0.2,
):
    paths = download_parquet_files(data_dir)
    train_tfms, eval_tfms = build_transforms(image_size)

    full_train = DeepfakeParquetDataset([paths["train"]], transform=train_tfms, max_samples=max_samples)
    test_set = DeepfakeParquetDataset([paths["test"]], transform=eval_tfms, max_samples=0)

    val_size = max(1, int(len(full_train) * val_fraction))
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = random_split(full_train, [train_size, val_size], generator=generator)

    # Validation must use deterministic transforms.
    eval_train = DeepfakeParquetDataset([paths["train"]], transform=eval_tfms, max_samples=max_samples)
    val_subset = Subset(eval_train, val_subset.indices)

    return train_subset, val_subset, test_set


def _balanced_subset(dataset: Dataset, max_samples: int) -> Dataset:
    if not max_samples or max_samples >= len(dataset):
        return dataset

    targets = getattr(dataset, "targets", None)
    if targets is None and isinstance(dataset, Subset):
        targets = [dataset.dataset.targets[i] for i in dataset.indices]
    if targets is None:
        indices = list(range(min(max_samples, len(dataset))))
        return Subset(dataset, indices)

    per_class = max(1, max_samples // len(set(targets)))
    indices = []
    for label in sorted(set(targets)):
        class_indices = [idx for idx, target in enumerate(targets) if int(target) == int(label)]
        indices.extend(class_indices[:per_class])
    return Subset(dataset, indices[:max_samples])


def make_imagefolder_datasets(
    dataset_root: str = "data/df40_light",
    image_size: int = 128,
    max_samples: int = 0,
    val_fraction: float = 0.2,
):
    train_tfms, eval_tfms = build_transforms(image_size)
    train_root = Path(dataset_root) / "train"
    test_root = Path(dataset_root) / "test"
    if not train_root.exists() or not test_root.exists():
        raise FileNotFoundError(
            f"Expected image folders at {train_root} and {test_root}. "
            "Run: python download_better_dataset.py --mode light"
        )

    full_train = ImageFolder(train_root, transform=train_tfms)
    eval_train = ImageFolder(train_root, transform=eval_tfms)
    test_set = ImageFolder(test_root, transform=eval_tfms)

    full_train = _balanced_subset(full_train, max_samples)
    eval_train = _balanced_subset(eval_train, max_samples)

    val_size = max(1, int(len(full_train) * val_fraction))
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(42)
    train_subset, val_subset = random_split(full_train, [train_size, val_size], generator=generator)
    val_subset = Subset(eval_train, val_subset.indices)

    return train_subset, val_subset, test_set


def class_counts(dataset: Dataset) -> Dict[str, int]:
    counts = {"fake": 0, "real": 0}
    for _, label in dataset:
        counts[LABELS[int(label)]] += 1
    return counts
