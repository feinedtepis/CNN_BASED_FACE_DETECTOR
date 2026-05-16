import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Quick wrapper for training with a chosen epoch count.")
    parser.add_argument("epochs", type=int, help="Number of epochs to train.")
    parser.add_argument("--max-samples", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dataset", choices=["small", "df40-light"], default="small")
    args = parser.parse_args()

    command = [
        sys.executable,
        "train.py",
        "--epochs",
        str(args.epochs),
        "--max-samples",
        str(args.max_samples),
        "--batch-size",
        str(args.batch_size),
        "--dataset",
        args.dataset,
    ]
    print("Running:", " ".join(command))
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
