import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader

from deepfake_data import LABELS, make_datasets, make_imagefolder_datasets
from models import CustomCNN, build_resnet18


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device, criterion):
    model.eval()
    losses, y_true, y_pred = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            losses.append(float(loss.item()))
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=0, zero_division=0
    )
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_fake": precision,
        "recall_fake": recall,
        "f1_fake": f1,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def train_one_model(name: str, model, train_loader, val_loader, device, epochs: int, lr: float):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4)
    model.to(device)
    history = []
    best_state, best_acc = None, -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        metrics = evaluate(model, val_loader, device, criterion)
        metrics["train_loss"] = float(np.mean(train_losses)) if train_losses else 0.0
        metrics["epoch"] = epoch
        history.append(metrics)

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        print(
            f"{name} epoch {epoch}/{epochs} "
            f"train_loss={metrics['train_loss']:.4f} "
            f"val_acc={metrics['accuracy']:.3f} f1_fake={metrics['f1_fake']:.3f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def save_plots(results: List[Dict], output_dir: Path) -> None:
    names = [r["name"] for r in results]
    val_acc = [r["best_val"]["accuracy"] for r in results]
    test_acc = [r["test"]["accuracy"] for r in results]

    x = np.arange(len(names))
    width = 0.38
    plt.figure(figsize=(11, 5))
    plt.bar(x - width / 2, val_acc, width, label="Validation", color="#2f6f73")
    plt.bar(x + width / 2, test_acc, width, label="Test", color="#c75c2f")
    plt.xticks(x, names, rotation=20, ha="right")
    plt.ylim(0, 1)
    plt.ylabel("Accuracy")
    plt.title("Deepfake Detection Accuracy: CNN Hyperparameters vs ResNet18")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_comparison.png", dpi=160)
    plt.close()

    plt.figure(figsize=(11, 5))
    for r in results:
        epochs = [h["epoch"] for h in r["history"]]
        losses = [h["loss"] for h in r["history"]]
        plt.plot(epochs, losses, marker="o", label=r["name"])
    plt.xlabel("Epoch")
    plt.ylabel("Validation loss")
    plt.title("Validation Loss Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curves.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4))
    if len(results) == 1:
        axes = [axes]
    for ax, r in zip(axes, results):
        cm = np.array(r["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="YlGnBu")
        ax.set_title(r["name"])
        ax.set_xticks([0, 1], ["fake", "real"])
        ax.set_yticks([0, 1], ["fake", "real"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.suptitle("Test Confusion Matrices")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def save_metrics_csv(results: List[Dict], output_dir: Path) -> None:
    rows = []
    for r in results:
        rows.append(
            {
                "model": r["name"],
                "stride": r.get("stride", ""),
                "padding": r.get("padding", ""),
                "lr": r["lr"],
                "best_val_accuracy": r["best_val"]["accuracy"],
                "test_accuracy": r["test"]["accuracy"],
                "test_precision_fake": r["test"]["precision_fake"],
                "test_recall_fake": r["test"]["recall_fake"],
                "test_f1_fake": r["test"]["f1_fake"],
            }
        )
    with (output_dir / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_checkpoint(result: Dict, image_size: int) -> Dict:
    return {
        "model_name": result["name"],
        "image_size": image_size,
        "labels": LABELS,
        "state_dict": result["model"].cpu().state_dict(),
        "config": {
            "stride": result.get("stride"),
            "padding": result.get("padding"),
            "type": "resnet18" if result["name"] == "ResNet18" else "custom_cnn",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=520)
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--dataset", choices=["small", "df40-light"], default="small")
    parser.add_argument("--df40-root", default="data/df40_light")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.dataset == "df40-light":
        train_set, val_set, test_set = make_imagefolder_datasets(
            dataset_root=args.df40_root, image_size=args.image_size, max_samples=args.max_samples
        )
    else:
        train_set, val_set, test_set = make_datasets(
            data_dir=args.data_dir, image_size=args.image_size, max_samples=args.max_samples
        )
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Samples: train={len(train_set)} val={len(val_set)} test={len(test_set)} labels={LABELS}")

    experiments = [
        {"name": "CNN s1 p1", "stride": 1, "padding": 1, "lr": 1e-3},
        {"name": "CNN s2 p1", "stride": 2, "padding": 1, "lr": 1e-3},
        {"name": "CNN s1 p0", "stride": 1, "padding": 0, "lr": 8e-4},
    ]

    results = []
    criterion = nn.CrossEntropyLoss()
    for exp in experiments:
        model = CustomCNN(stride=exp["stride"], padding=exp["padding"])
        model, history = train_one_model(
            exp["name"], model, train_loader, val_loader, device, args.epochs, exp["lr"]
        )
        test_metrics = evaluate(model, test_loader, device, criterion)
        best_val = max(history, key=lambda h: h["accuracy"])
        results.append({**exp, "history": history, "best_val": best_val, "test": test_metrics, "model": model})

    resnet = build_resnet18()
    resnet, history = train_one_model("ResNet18", resnet, train_loader, val_loader, device, args.epochs, 5e-4)
    test_metrics = evaluate(resnet, test_loader, device, criterion)
    results.append(
        {
            "name": "ResNet18",
            "lr": 5e-4,
            "history": history,
            "best_val": max(history, key=lambda h: h["accuracy"]),
            "test": test_metrics,
            "model": resnet,
        }
    )

    save_plots(results, output_dir)
    save_metrics_csv(results, output_dir)

    best = max(results, key=lambda r: r["test"]["accuracy"])
    best_cnn = max((r for r in results if r["name"].startswith("CNN")), key=lambda r: r["test"]["accuracy"])
    resnet_result = next(r for r in results if r["name"] == "ResNet18")

    torch.save(build_checkpoint(best, args.image_size), output_dir / "best_model.pt")
    torch.save(build_checkpoint(best_cnn, args.image_size), output_dir / "custom_cnn.pt")
    torch.save(build_checkpoint(resnet_result, args.image_size), output_dir / "resnet18.pt")

    serializable = [{k: v for k, v in r.items() if k != "model"} for r in results]
    with (output_dir / "results.json").open("w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Best model: {best['name']} test_acc={best['test']['accuracy']:.3f}")
    print(f"Saved outputs to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
