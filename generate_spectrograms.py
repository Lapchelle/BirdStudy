"""Generate configured log-mel NumPy arrays for every manifest fragment."""

import argparse
import json
from pathlib import Path

import numpy as np

from bird_pipeline.audio import read_wav
from bird_pipeline.config import EXPECTED_CONFIG, SAMPLE_RATE, WINDOW_SEC
from bird_pipeline.features import log_mel_spectrogram
from bird_pipeline.manifest import (
    ensure_unique_fragment_ids,
    read_manifest,
    require_columns,
)


def generate_spectrograms(input_dir, output_dir, manifest_path):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    rows, columns = read_manifest(manifest_path)
    require_columns(columns, ["fragment_id", "duration_sec"], manifest_path)
    ensure_unique_fragment_ids(rows, manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    for row in rows:
        fragment_id = row["fragment_id"].strip()
        duration = float(row["duration_sec"])
        if abs(duration - WINDOW_SEC) > 1e-6:
            raise ValueError(f"{fragment_id} has duration {duration}, expected {WINDOW_SEC}")
        audio_path = input_dir / fragment_id
        if not audio_path.is_file():
            raise FileNotFoundError(f"Fragment listed in manifest was not found: {audio_path}")
        samples = read_wav(audio_path, SAMPLE_RATE)
        expected_samples = round(WINDOW_SEC * SAMPLE_RATE)
        if abs(samples.size - expected_samples) > 1:
            raise ValueError(
                f"{fragment_id} contains {samples.size} samples; expected {expected_samples}"
            )
        matrix = log_mel_spectrogram(samples)
        np.save(output_dir / f"{Path(fragment_id).stem}.npy", matrix)

    config_path = output_dir / "window_config.json"
    config_path.write_text(
        json.dumps(EXPECTED_CONFIG, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Generated {len(rows)} spectrograms in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Directory containing fragment WAV files")
    parser.add_argument("--output", required=True, help="Directory for .npy files")
    parser.add_argument("--manifest", required=True, help="Canonical manifest CSV")
    args = parser.parse_args()
    generate_spectrograms(args.input, args.output, args.manifest)


if __name__ == "__main__":
    main()