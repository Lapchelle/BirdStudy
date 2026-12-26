"""Export the trained CNN with dynamically quantized INT8 linear layers."""

import argparse
from pathlib import Path

from bird_pipeline.config import EXPECTED_CONFIG
from train_nn1 import BirdSpectrogramDataset


def quantize(model_path, manifest_path, spectro_dir, output_path, calibration_split="train"):
    try:
        import torch
        from torch.utils.data import DataLoader
        from bird_pipeline.model import BirdCNN
    except ImportError as error:
        raise RuntimeError("Quantization requires PyTorch; install project requirements first.") from error
    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(model_path, map_location="cpu")
    if checkpoint.get("architecture") != "BirdCNN-v1":
        raise ValueError("Unsupported model architecture in checkpoint")
    if checkpoint.get("window_config") != EXPECTED_CONFIG:
        raise ValueError("Checkpoint window_config does not match the current spectrogram config")

    model = BirdCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    dataset = BirdSpectrogramDataset(manifest_path, spectro_dir, calibration_split)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    example = None
    with torch.no_grad():
        for inputs, _ in loader:
            if example is None:
                example = inputs[:1]
            model(inputs)

    quantized_model = torch.ao.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    ).eval()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    traced = torch.jit.trace(quantized_model, example)
    traced.save(str(output_path))
    print(
        f"Saved dynamic INT8 model to {output_path}; processed {len(dataset)} "
        f"{calibration_split} examples (convolution layers remain FP32)."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="best_model.pt from train_nn1.py")
    parser.add_argument("--manifest", required=True, help="Canonical manifest CSV")
    parser.add_argument("--spectro", required=True, help="Directory containing .npy files")
    parser.add_argument("--output", required=True, help="Output TorchScript file")
    parser.add_argument("--calibration-split", default="train", choices=("train", "val"))
    args = parser.parse_args()
    quantize(args.model, args.manifest, args.spectro, args.output, args.calibration_split)


if __name__ == "__main__":
    main()