"""Check manifest, splits, configured features, and dataset balance."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bird_pipeline.config import (
    EXPECTED_CONFIG,
    N_MELS,
    VALID_FRAGMENT_TYPES,
    VALID_LABELS,
    WINDOW_SEC,
)
from bird_pipeline.manifest import (
    ensure_unique_fragment_ids,
    read_manifest,
    require_columns,
)


def validate_dataset(manifest_path, spectrogram_dir, field_source="field_"):
    if not field_source.strip():
        raise ValueError("field_source must not be empty")
    rows, columns = read_manifest(manifest_path)
    required = [
        "fragment_id",
        "source_file",
        "duration_sec",
        "label",
        "fragment_type",
        "split",
        "window_config",
    ]
    require_columns(columns, required, manifest_path)
    ensure_unique_fragment_ids(rows, manifest_path)
    errors = []
    spectrogram_dir = Path(spectrogram_dir)

    config_path = spectrogram_dir / "window_config.json"
    try:
        stored_config = json.loads(config_path.read_text(encoding="utf-8"))
        if stored_config != EXPECTED_CONFIG:
            errors.append("window_config.json does not match the shared expected config")
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"Cannot read {config_path}: {error}")

    expected_spectrograms = set()
    label_counts = Counter()
    type_counts = Counter()
    for row in rows:
        fragment_id = row["fragment_id"].strip()
        fragment_path = Path(fragment_id)
        if fragment_path.name != fragment_id or fragment_path.suffix.lower() != ".wav":
            errors.append(f"Invalid fragment_id path: {fragment_id!r}")
            continue
        expected_spectrograms.add(fragment_path.with_suffix(".npy").name)

        try:
            duration = float(row["duration_sec"])
            if abs(duration - WINDOW_SEC) > 1e-6:
                errors.append(f"{fragment_id} duration is {duration}, expected {WINDOW_SEC}")
        except (TypeError, ValueError):
            errors.append(f"{fragment_id} has an invalid duration_sec")

        try:
            row_config = json.loads(row["window_config"])
            if row_config != EXPECTED_CONFIG:
                errors.append(f"{fragment_id} has a different window_config")
        except (TypeError, json.JSONDecodeError):
            errors.append(f"{fragment_id} has a missing or invalid window_config")

        label = row["label"].strip().lower()
        fragment_type = row["fragment_type"].strip().lower()
        if label:
            if label not in VALID_LABELS:
                errors.append(f"{fragment_id} has unknown label {label!r}")
            else:
                label_counts[label] += 1
        if fragment_type:
            if fragment_type not in VALID_FRAGMENT_TYPES:
                errors.append(f"{fragment_id} has unknown fragment_type {fragment_type!r}")
            elif label != "bird":
                errors.append(f"{fragment_id} has fragment_type but is not labeled bird")
            else:
                type_counts[fragment_type] += 1
        if label == "bird" and not fragment_type:
            errors.append(f"{fragment_id} is labeled bird without fragment_type")

        split = row["split"].strip().lower()
        source_file = row["source_file"].strip()
        if split and split not in {"train", "val", "test"}:
            errors.append(f"{fragment_id} has unknown split {split!r}")
        is_field_source = field_source.casefold() in source_file.casefold()
        if split == "test" and not is_field_source:
            errors.append(f"Non-field source {source_file!r} is assigned to test")
        if is_field_source and split != "test":
            errors.append(f"Field source {source_file!r} must be assigned to test")

    if not rows:
        errors.append("Manifest contains no fragments")
    if not label_counts["bird"] or not label_counts["no_bird"]:
        errors.append("Both bird and no_bird labels are required for balance validation")
    else:
        ratio = label_counts["bird"] / label_counts["no_bird"]
        if not 0.8 <= ratio <= 1.2:
            errors.append(f"bird/no_bird ratio is {ratio:.3f}; expected 0.8–1.2")

    positive_count = label_counts["bird"]
    if positive_count:
        targets = {"dense": 0.4, "sparse": 0.4, "truncated": 0.2}
        for fragment_type, target in targets.items():
            observed = type_counts[fragment_type] / positive_count
            if abs(observed - target) > 0.10:
                errors.append(
                    f"{fragment_type} share is {observed:.1%}; expected about {target:.0%} "
                    "(tolerance ±10 percentage points)"
                )

    actual_spectrograms = {
        path.name for path in spectrogram_dir.glob("*.npy") if path.is_file()
    }
    for missing in sorted(expected_spectrograms - actual_spectrograms):
        errors.append(f"Missing spectrogram: {missing}")
    for extra in sorted(actual_spectrograms - expected_spectrograms):
        errors.append(f"Spectrogram has no manifest row: {extra}")
    for name in sorted(expected_spectrograms & actual_spectrograms):
        try:
            matrix = np.load(spectrogram_dir / name, allow_pickle=False)
            if matrix.ndim != 2 or matrix.shape[0] != N_MELS or not 200 <= matrix.shape[1] <= 230:
                errors.append(f"{name} has shape {matrix.shape}; expected (128, about 218)")
            if not np.isfinite(matrix).all():
                errors.append(f"{name} contains non-finite values")
        except (OSError, ValueError) as error:
            errors.append(f"Cannot read spectrogram {name}: {error}")

    print(f"Fragments: {len(rows)}; labels: {dict(label_counts)}; types: {dict(type_counts)}")
    if errors:
        print(f"Validation failed with {len(errors)} issue(s):")
        for error in errors:
            print(f"- {error}")
        return False
    print("Dataset validation passed.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Canonical manifest CSV")
    parser.add_argument("--spectro", required=True, help="Directory containing .npy files and window_config.json")
    parser.add_argument("--field-source", default="field_", help="Marker in source_file for field recordings")
    args = parser.parse_args()
    if not validate_dataset(args.manifest, args.spectro, args.field_source):
        raise SystemExit(1)


if __name__ == "__main__":
    main()