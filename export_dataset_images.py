import argparse
from pathlib import Path

import pandas as pd

from deepfake_data import image_from_parquet_cell


LABEL_NAMES = {0: "fake", 1: "real"}


def export_split(split: str, count_per_class: int, output_dir: Path) -> None:
    parquet_path = Path("data/raw/data") / f"{split}-00000-of-00001.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Could not find {parquet_path}. Run train.py once to download the dataset.")

    df = pd.read_parquet(parquet_path, columns=["image", "label"])
    print(f"{split} label counts:", df["label"].value_counts().to_dict(), "(0=fake, 1=real)")

    for label, label_name in LABEL_NAMES.items():
        rows = df[df["label"] == label].head(count_per_class)
        label_dir = output_dir / split / label_name
        label_dir.mkdir(parents=True, exist_ok=True)

        for export_idx, (row_idx, row) in enumerate(rows.iterrows(), start=1):
            image = image_from_parquet_cell(row["image"])
            save_path = label_dir / f"{split}_{label_name}_{export_idx:03d}_row_{row_idx}.png"
            image.save(save_path)
            print(f"Saved {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Export parquet dataset images as PNG files.")
    parser.add_argument("--split", choices=["train", "test", "both"], default="train")
    parser.add_argument("--count-per-class", type=int, default=10)
    parser.add_argument("--output-dir", default="dataset_preview")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    splits = ["train", "test"] if args.split == "both" else [args.split]
    for split in splits:
        export_split(split, args.count_per_class, output_dir)


if __name__ == "__main__":
    main()
