"""Merge Label Studio CSV annotations into the canonical fragment manifest."""

import argparse
import csv
import json
from pathlib import Path

from bird_pipeline.config import VALID_FRAGMENT_TYPES, VALID_LABELS
from bird_pipeline.manifest import (
    ensure_unique_fragment_ids,
    read_manifest,
    require_columns,
    write_manifest,
)


def _parse_value(value):
    if value is None or value == "":
        return None
    if isinstance(value, str):
        try:
            return _parse_value(json.loads(value))
        except (json.JSONDecodeError, TypeError):
            return value.strip() or None
    if isinstance(value, list):
        for item in value:
            parsed = _parse_value(item)
            if parsed is not None:
                return parsed
        return None
    if isinstance(value, dict):
        if "from_name" in value and "value" in value:
            return _parse_value(value["value"])
        if "choices" in value:
            return _parse_value(value["choices"])
        for key in ("result", "annotations", "value"):
            if key in value:
                parsed = _parse_value(value[key])
                if parsed is not None:
                    return parsed
    return None


def extract_choice(row, choice_name):
    """Extract a choice from flattened columns or Label Studio result JSON."""
    direct_columns = [
        value
        for column, value in row.items()
        if column and (column == choice_name or column.endswith("." + choice_name))
    ]
    for value in direct_columns:
        parsed = _parse_value(value)
        if parsed is not None:
            return str(parsed).strip().lower()

    def find_nested_choice(value):
        if isinstance(value, list):
            for item in value:
                found = find_nested_choice(item)
                if found is not None:
                    return found
        elif isinstance(value, dict):
            if value.get("from_name") == choice_name:
                return _parse_value(value.get("value"))
            for item in value.values():
                found = find_nested_choice(item)
                if found is not None:
                    return found
        return None

    for column, value in row.items():
        if column in {"annotations.result", "result", "annotations"}:
            try:
                results = json.loads(value) if isinstance(value, str) else value
            except (json.JSONDecodeError, TypeError):
                continue
            parsed = find_nested_choice(results)
            if parsed is not None:
                return str(parsed).strip().lower()
    return ""


def _read_export(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as export_file:
        reader = csv.DictReader(export_file)
        if not reader.fieldnames:
            raise ValueError(f"Label Studio export has no header: {path}")
        rows = list(reader)

    annotations = {}
    for row in rows:
        if not row or not any((value or "").strip() for value in row.values()):
            continue
        fragment_id = (row.get("data.fragment_id") or row.get("fragment_id") or "").strip()
        if not fragment_id:
            raise ValueError("Label Studio export row is missing data.fragment_id")
        if fragment_id in annotations:
            raise ValueError(f"Multiple Label Studio rows found for {fragment_id}")

        label = (
            extract_choice(row, "label_l1")
            or extract_choice(row, "label")
            or extract_choice(row, "bird_presence")
        )
        fragment_type = extract_choice(row, "fragment_type") or extract_choice(row, "bird_type")
        if label and label not in VALID_LABELS:
            raise ValueError(f"Unknown label {label!r} for {fragment_id}")
        if fragment_type and fragment_type not in VALID_FRAGMENT_TYPES:
            raise ValueError(f"Unknown fragment_type {fragment_type!r} for {fragment_id}")
        if label and label != "bird":
            fragment_type = ""
        annotations[fragment_id] = (label, fragment_type)
    return annotations


def sync_annotations(manifest_path, export_path, output_path=None):
    rows, columns = read_manifest(manifest_path)
    require_columns(columns, ["fragment_id", "label", "fragment_type"], manifest_path)
    ensure_unique_fragment_ids(rows, manifest_path)
    annotations = _read_export(export_path)
    manifest_ids = {row["fragment_id"].strip() for row in rows}
    unknown_ids = sorted(set(annotations) - manifest_ids)
    if unknown_ids:
        raise ValueError("Export contains unknown fragment_id values: " + ", ".join(unknown_ids[:5]))

    updated = 0
    for row in rows:
        label, fragment_type = annotations.get(row["fragment_id"].strip(), ("", ""))
        if label:
            row["label"] = label
            row["fragment_type"] = fragment_type
            updated += 1

    destination = output_path or manifest_path
    write_manifest(destination, rows, columns)
    print(f"Updated annotations for {updated} fragments in {destination}")
    return updated


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="manifest_fragments.csv", help="Canonical manifest CSV")
    parser.add_argument("--export", default="data_labeled.csv", help="Label Studio CSV export")
    parser.add_argument("--output", help="Output CSV (default: update manifest in place)")
    args = parser.parse_args(argv)
    sync_annotations(args.manifest, args.export, args.output)


if __name__ == "__main__":
    main()