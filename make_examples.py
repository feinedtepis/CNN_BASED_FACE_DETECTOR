from pathlib import Path

import pandas as pd

from deepfake_data import image_from_parquet_cell


def main():
    output_dir = Path("examples")
    output_dir.mkdir(exist_ok=True)
    df = pd.read_parquet("data/raw/data/test-00000-of-00001.parquet", columns=["image", "label"])

    for label, name in [(0, "known_fake.png"), (1, "known_real.png")]:
        idx = int(df[df["label"] == label].index[0])
        image = image_from_parquet_cell(df.loc[idx, "image"])
        image.save(output_dir / name)
        print(f"Saved {output_dir / name} from test row {idx}")


if __name__ == "__main__":
    main()
