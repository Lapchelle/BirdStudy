"""Assign recording-level train/validation splits and field-only test data."""

import argparse
import random

from bird_pipeline.manifest import (
    ensure_unique_fragment_ids,
    read_manifest,
    require_columns,
    write_manifest,
)


def split_dataset(manifest_path, field_source="field_", seed=42):
    if not field_source.strip():
        raise ValueError("field_source must not be empty")
    rows, columns = read_manifest(manifest_path)
    require_columns(columns, ["fragment_id", "source_file", "split"], manifest_path)
    ensure_unique_fragment_ids(rows, manifest_path)

    field_marker = field_source.casefold()
    sources = sorted(
        {
            row["source_file"].strip()
            for row in rows
            if row["source_file"].strip()
            and field_marker not in row["source_file"].strip().casefold()
        }
    )
    randomized_sources = sources.copy()
    random.Random(seed).shuffle(randomized_sources)
    train_count = round(len(sources) * 0.70)
    validation_count = round(len(sources) * 0.15)
    if sources and train_count == 0:
        train_count = 1
    if len(sources) > 1 and validation_count == 0 and train_count < len(sources):
        validation_count = 1

    train_sources = set(randomized_sources[:train_count])
    validation_sources = set(
        randomized_sources[train_count : train_count + validation_count]
    )
    for row in rows:
        source_file = row["source_file"].strip()
        if field_marker in source_file.casefold():
            row["split"] = "test"
        elif source_file in train_sources:
            row["split"] = "train"
        elif source_file in validation_sources:
            row["split"] = "val"
        else:
            row["split"] = ""

    write_manifest(manifest_path, rows, columns)
    counts = {name: sum(row["split"] == name for row in rows) for name in ("train", "val", "test")}
    unused = sum(not row["split"] for row in rows)
    print(f"Assigned splits: {counts}; unassigned non-field fragments: {unused}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Canonical manifest CSV")
    parser.add_argument("--field-source", default="field_", help="Marker in source_file for field recordings")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic source-level shuffle seed")
    args = parser.parse_args()
    split_dataset(args.manifest, args.field_source, args.seed)


if __name__ == "__main__":
    main()