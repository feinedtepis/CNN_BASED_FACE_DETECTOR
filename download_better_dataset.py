import argparse
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download


REPO_ID = "pujanpaudel/deepfake_face_classification"


def _extract_zip(zip_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(destination)


def _find_class_parent(root: Path) -> Path:
    wanted = {"fake", "real"}
    candidates = [root] + [path for path in root.rglob("*") if path.is_dir()]
    for candidate in candidates:
        children = {child.name.lower() for child in candidate.iterdir() if child.is_dir()}
        if wanted.issubset(children):
            return candidate
    raise FileNotFoundError(f"Could not find fake/real class folders under {root}")


def _copy_imagefolder(src_parent: Path, dst_parent: Path) -> None:
    dst_parent.mkdir(parents=True, exist_ok=True)
    for class_name in ["fake", "real"]:
        src = next(path for path in src_parent.iterdir() if path.is_dir() and path.name.lower() == class_name)
        dst = dst_parent / class_name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)


def prepare_light_dataset(output_root: Path) -> None:
    raw_root = output_root / "_raw"
    raw_root.mkdir(parents=True, exist_ok=True)

    downloads = {
        "train": hf_hub_download(
            repo_id=REPO_ID,
            filename="val.zip",
            repo_type="dataset",
            local_dir=str(raw_root),
        ),
        "test": hf_hub_download(
            repo_id=REPO_ID,
            filename="test.zip",
            repo_type="dataset",
            local_dir=str(raw_root),
        ),
    }

    for split, zip_path in downloads.items():
        extracted = raw_root / f"{split}_extracted"
        if extracted.exists():
            shutil.rmtree(extracted)
        _extract_zip(Path(zip_path), extracted)
        class_parent = _find_class_parent(extracted)
        _copy_imagefolder(class_parent, output_root / split)

    print(f"Prepared DF40 light dataset at: {output_root.resolve()}")
    print("Train source: val.zip from the HF dataset, used as a practical balanced training split.")
    print("Test source: test.zip from the HF dataset.")
    print("Expected structure:")
    print(f"  {output_root / 'train' / 'fake'}")
    print(f"  {output_root / 'train' / 'real'}")
    print(f"  {output_root / 'test' / 'fake'}")
    print(f"  {output_root / 'test' / 'real'}")


def main():
    parser = argparse.ArgumentParser(description="Download a better balanced DF40-derived dataset.")
    parser.add_argument("--mode", choices=["light"], default="light")
    parser.add_argument("--output-root", default="data/df40_light")
    args = parser.parse_args()

    prepare_light_dataset(Path(args.output_root))


if __name__ == "__main__":
    main()
