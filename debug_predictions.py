import pandas as pd

from app import predict_hf, predict_local
from deepfake_data import image_from_parquet_cell
from efficientnet_analyzer import predict_efficientnet


def main():
    df = pd.read_parquet("data/raw/data/test-00000-of-00001.parquet", columns=["image", "label"])
    print("Test label counts:", df["label"].value_counts().to_dict(), "(0=fake, 1=real)")

    for label in sorted(df["label"].unique()):
        idx = int(df[df["label"] == label].index[0])
        image = image_from_parquet_cell(df.loc[idx, "image"])
        expected = "fake" if label == 0 else "real"
        print(f"\nKnown {expected} sample, row {idx}")
        for model_name in ["Custom CNN", "ResNet18"]:
            scores, note = predict_local(image, model_name)
            print(model_name, scores, note)
        scores, note = predict_hf(image)
        print("Hugging Face ViT", scores, note)
        scores, note = predict_efficientnet(image)
        print("Pretrained EfficientNet-B0 CNN", scores, note)


if __name__ == "__main__":
    main()
