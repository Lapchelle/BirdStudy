"""Train a baseline bird/no-bird CNN from manifest-defined splits."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from bird_pipeline.config import EXPECTED_CONFIG
from bird_pipeline.manifest import (
    ensure_unique_fragment_ids,
    read_manifest,
    require_columns,
)


class BirdSpectrogramDataset:
    def __init__(self, manifest_path, spectro_dir, split):
        rows, columns = read_manifest(manifest_path)
        require_columns(columns, ["fragment_id", "label", "split"], manifest_path)
        ensure_unique_fragment_ids(rows, manifest_path)
        self.spectro_dir = Path(spectro_dir)
        self.rows = [
            row
            for row in rows
            if row["split"].strip() == split
            and row["label"].strip().lower() in {"bird", "no_bird"}
        ]
        if not self.rows:
            raise ValueError(f"No labeled examples found for split {split!r}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch

        row = self.rows[index]
        fragment_id = row["fragment_id"].strip()
        if Path(fragment_id).name != fragment_id:
            raise ValueError(f"Invalid fragment_id path: {fragment_id!r}")
        path = self.spectro_dir / f"{Path(fragment_id).stem}.npy"
        spectrogram = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
        if spectrogram.ndim != 2 or not np.isfinite(spectrogram).all():
            raise ValueError(f"Invalid spectrogram: {path}")
        label = 1 if row["label"].strip().lower() == "bird" else 0
        return torch.from_numpy(spectrogram).unsqueeze(0), label


def _metrics(model, loader, device, criterion):
    import torch
    model.eval()
    total_loss = 0.0
    targets = []
    predictions = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            logits = model(inputs)
            total_loss += criterion(logits, labels).item() * labels.size(0)
            targets.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    true_positive = sum(target == 1 and prediction == 1 for target, prediction in zip(targets, predictions))
    false_positive = sum(target == 0 and prediction == 1 for target, prediction in zip(targets, predictions))
    false_negative = sum(target == 1 and prediction == 0 for target, prediction in zip(targets, predictions))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {
        "loss": total_loss / len(targets),
        "accuracy": sum(target == prediction for target, prediction in zip(targets, predictions)) / len(targets),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "examples": len(targets),
    }


def train(manifest_path, spectro_dir, output_dir, epochs=30, batch_size=32, learning_rate=1e-3, seed=42):
    try:
        import torch
        from torch.utils.data import DataLoader
        from bird_pipeline.model import BirdCNN
    except ImportError as error:
        raise RuntimeError("Training requires PyTorch; install project requirements first.") from error
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_dataset = BirdSpectrogramDataset(manifest_path, spectro_dir, "train")
    validation_dataset = BirdSpectrogramDataset(manifest_path, spectro_dir, "val")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BirdCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_epoch = 0
    patience = 5
    wait = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()

        validation_metrics = _metrics(model, validation_loader, device, criterion)
        history.append({"epoch": epoch, "validation": validation_metrics})
        print(
            f"Epoch {epoch}/{epochs}: val_loss={validation_metrics['loss']:.4f}, "
            f"val_accuracy={validation_metrics['accuracy']:.3f}"
        )
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            best_epoch = epoch
            wait = 0
            torch.save(
                {
                    "architecture": "BirdCNN-v1",
                    "model_state_dict": model.state_dict(),
                    "window_config": EXPECTED_CONFIG,
                    "seed": seed,
                    "epoch": epoch,
                },
                output_dir / "best_model.pt",
            )
        else:
            wait += 1
            if wait >= patience:
                break

    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = None
    try:
        test_dataset = BirdSpectrogramDataset(manifest_path, spectro_dir, "test")
    except ValueError:
        test_dataset = None
    if test_dataset is not None:
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        test_metrics = _metrics(model, test_loader, device, criterion)

    summary = {
        "best_epoch": best_epoch,
        "validation": history[best_epoch - 1]["validation"],
        "test": test_metrics,
        "history": history,
        "device": str(device),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved best model and metrics in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Canonical manifest CSV")
    parser.add_argument("--spectro", required=True, help="Directory containing .npy files")
    parser.add_argument("--output", required=True, help="Directory for model and metrics")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs and batch-size must be positive; learning-rate must be > 0")
    train(
        args.manifest,
        args.spectro,
        args.output,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.seed,
    )


if __name__ == "__main__":
    main()