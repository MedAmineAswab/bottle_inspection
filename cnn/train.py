import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CLASSES, MaskDataset
from model import DefectMaskCNN


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc = float(np.mean(np.array(all_preds) == np.array(all_targets)))
    return avg_loss, acc, all_targets, all_preds


def train(
    csv_path: Path,
    checkpoint_path: Path,
    epochs: int = 60,
    batch_size: int = 16,
    lr: float = 1e-3,
    val_size: float = 0.2,
    seed: int = 42,
) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(csv_path)
    train_df, val_df = train_test_split(
        df,
        test_size=val_size,
        random_state=seed,
        stratify=df["categorie"],
    )

    train_ds = MaskDataset(train_df, augment=True)
    val_ds = MaskDataset(val_df, augment=False)

    # Verify tensor contract: shape (1, 244, 244) and binary values {0, 1}
    sample_x, _ = train_ds[0]
    assert sample_x.shape == (1, 244, 244), f"Unexpected shape: {sample_x.shape}"
    unique_vals = set(torch.unique(sample_x).tolist())
    assert unique_vals.issubset({0.0, 1.0}), f"Non-binary values: {unique_vals}"

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = DefectMaskCNN(num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_val_loss = float("inf")

    print(
        f"Training on {device} | train={len(train_ds)} samples, val={len(val_ds)} samples | "
        f"input_shape={tuple(sample_x.shape)}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)

        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": CLASSES,
                    "val_acc": best_val_acc,
                    "val_loss": best_val_loss,
                    "epoch": epoch,
                },
                checkpoint_path,
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
            )

    # Final evaluation using the best saved checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    val_loss, val_acc, y_true, y_pred = evaluate(model, val_loader, criterion, device)

    print(
        f"\nBest checkpoint (epoch {ckpt['epoch']}): val_loss={val_loss:.4f}, val_acc={val_acc:.3f}"
    )
    print("\nClassification Report (Validation):")
    print(classification_report(y_true, y_pred, target_names=CLASSES, zero_division=0))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true, y_pred))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DefectMaskCNN on binary masks")
    parser.add_argument("--csv", type=Path, default=Path("data/dataset.csv"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best_cnn.pt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        csv_path=args.csv,
        checkpoint_path=args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        val_size=args.val_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
