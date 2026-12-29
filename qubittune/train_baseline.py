import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from torch.utils.data import DataLoader, TensorDataset

from .data import load_data
from .model import SimpleCNN
from .reproducibility import get_device, set_seed


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(1) == labels).sum().item()
            total += labels.size(0)
    return correct / total


def main():
    parser = argparse.ArgumentParser(description="Train the QubitTune MNIST CNN baseline")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.25)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    x, y, x_val, y_val = load_data("mnist", 50000, 10000, args.seed)
    train_loader = DataLoader(TensorDataset(x, y), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=512)
    model = SimpleCNN(depth=2, width=32, dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_val = 0.0
    history = []
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    print(f"Device: {device}; training examples: {len(train_loader.dataset)}; "
          f"validation examples: {len(val_loader.dataset)}")
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = examples = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            examples += labels.size(0)
        val_accuracy = evaluate(model, val_loader, device)
        epoch_train_loss = loss_sum / examples
        history.append({
            "epoch": epoch,
            "train_loss": epoch_train_loss,
            "validation_accuracy": val_accuracy,
        })
        print(f"Epoch {epoch}/{args.epochs} | train_loss={epoch_train_loss:.4f} | "
              f"validation_accuracy={val_accuracy:.4f}")
        if val_accuracy > best_val:
            best_val = val_accuracy
            torch.save(model.state_dict(), output_dir / "baseline_best.pt")

    result = {
        "method": "baseline",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "dropout": args.dropout,
        "best_validation_accuracy": best_val,
        "history": history,
        "elapsed_seconds": round(time.perf_counter() - start, 2),
        "device": str(device),
    }
    with (output_dir / "baseline.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Saved validation-best checkpoint and run metadata under {output_dir}/")


if __name__ == "__main__":
    main()
