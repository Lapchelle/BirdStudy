"""Create a deterministic, balanced subset from labeled manifest rows."""

import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from bird_pipeline.config import VALID_FRAGMENT_TYPES, VALID_LABELS
from bird_pipeline.manifest import (
    ensure_unique_fragment_ids,
    read_manifest,
    require_columns,
    write_manifest,
)


TYPE_TARGETS = {"dense": 0.4, "sparse": 0.4, "truncated": 0.2}


def _type_quotas(count):
    quotas = {name: int(count * target) for name, target in TYPE_TARGETS.items()}
    remaining = count - sum(quotas.values())
    type_order = tuple(TYPE_TARGETS)
    remainders = sorted(
        TYPE_TARGETS,
        key=lambda name: (
            -(count * TYPE_TARGETS[name] - quotas[name]),
            type_order.index(name),
        ),
    )
    for name in remainders[:remaining]:
        quotas[name] += 1
    if any(abs(quotas[name] / count - target) > 0.10 for name, target in TYPE_TARGETS.items()):
        raise ValueError(
            f"Cannot meet the validator's 40/40/20 type balance with {count} bird examples"
        )
    return quotas


def balance_dataset(
    manifest_path,
    spectrogram_dir,
    output_manifest_path,
    output_spectrogram_dir,
    per_class=None,
    seed=42,
):
    rows, columns = read_manifest(manifest_path)
    require_columns(columns, ["fragment_id", "label", "fragment_type"], manifest_path)
    ensure_unique_fragment_ids(rows, manifest_path)

    by_label = defaultdict(list)
    birds_by_type = defaultdict(list)
    for row in rows:
        label = row["label"].strip().lower()
        fragment_type = row["fragment_type"].strip().lower()
        if not label or label == "unsure":
            continue
        if label not in VALID_LABELS:
            raise ValueError(f"Unknown label {label!r} for {row['fragment_id']}")
        by_label[label].append(row)
        if label == "bird":
            if fragment_type not in VALID_FRAGMENT_TYPES:
                raise ValueError(f"Invalid fragment_type {fragment_type!r} for {row['fragment_id']}")
            birds_by_type[fragment_type].append(row)
        elif fragment_type:
            raise ValueError(f"Non-bird fragment {row['fragment_id']} has a fragment_type")

    available = min(len(by_label["bird"]), len(by_label["no_bird"]))
    if per_class is None:
        per_class = available
    if per_class < 1:
        raise ValueError("The manifest must contain labeled bird and no_bird fragments")
    if per_class > available:
        raise ValueError(
            f"Requested {per_class} examples per class, but only {available} are available"
        )

    type_quotas = _type_quotas(per_class)
    for fragment_type, quota in type_quotas.items():
        if len(birds_by_type[fragment_type]) < quota:
            raise ValueError(
                f"Need {quota} {fragment_type} bird examples, found "
                f"{len(birds_by_type[fragment_type])}"
            )

    chooser = random.Random(seed)
    selected_ids = set()
    for fragment_type, quota in type_quotas.items():
        selected_ids.update(
            row["fragment_id"]
            for row in chooser.sample(birds_by_type[fragment_type], quota)
        )
    selected_ids.update(
        row["fragment_id"]
        for row in chooser.sample(by_label["no_bird"], per_class)
    )
    selected_rows = [row for row in rows if row["fragment_id"] in selected_ids]

    source_dir = Path(spectrogram_dir)
    output_dir = Path(output_spectrogram_dir)
    output_manifest = Path(output_manifest_path)
    if Path(manifest_path).resolve() == output_manifest.resolve():
        raise ValueError("Output manifest must not overwrite the source manifest")
    if source_dir.resolve() == output_dir.resolve():
        raise ValueError("Output spectrogram directory must differ from the source directory")

    config_path = source_dir / "window_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing spectrogram config: {config_path}")
    spectrogram_pairs = []
    for row in selected_rows:
        fragment_id = row["fragment_id"].strip()
        fragment_path = Path(fragment_id)
        if fragment_path.name != fragment_id or fragment_path.suffix.lower() != ".wav":
            raise ValueError(f"Invalid fragment_id path: {fragment_id!r}")
        source_spectrogram = source_dir / fragment_path.with_suffix(".npy").name
        if not source_spectrogram.is_file():
            raise FileNotFoundError(f"Missing spectrogram: {source_spectrogram}")
        spectrogram_pairs.append((source_spectrogram, output_dir / source_spectrogram.name))

    expected_names = {destination.name for _, destination in spectrogram_pairs}
    stale_names = {
        path.name for path in output_dir.glob("*.npy") if path.name not in expected_names
    }
    if stale_names:
        raise ValueError(
            f"Output directory contains unrelated spectrograms: {', '.join(sorted(stale_names))}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for source_spectrogram, destination in spectrogram_pairs:
        shutil.copy2(source_spectrogram, destination)
    shutil.copy2(config_path, output_dir / config_path.name)
    write_manifest(output_manifest, selected_rows, columns)

    label_counts = Counter(row["label"].strip().lower() for row in selected_rows)
    type_counts = Counter(
        row["fragment_type"].strip().lower()
        for row in selected_rows
        if row["label"].strip().lower() == "bird"
    )
    print(
        f"Created {len(selected_rows)} fragments; labels: {dict(label_counts)}; "
        f"types: {dict(type_counts)}"
    )
    return selected_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Labeled source manifest CSV")
    parser.add_argument("--spectro", required=True, help="Source directory containing .npy files")
    parser.add_argument("--output-manifest", required=True, help="Path for the balanced manifest")
    parser.add_argument("--output-spectro", required=True, help="Directory for balanced .npy files")
    parser.add_argument(
        "--per-class",
        type=int,
        help="Number of bird and no_bird rows; defaults to the smaller class size",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic sampling")
    args = parser.parse_args()
    if args.per_class is not None and args.per_class < 1:
        parser.error("per-class must be positive")
    balance_dataset(
        args.manifest,
        args.spectro,
        args.output_manifest,
        args.output_spectro,
        args.per_class,
        args.seed,
    )


if __name__ == "__main__":
    main()