"""CSV manifest helpers shared by the pipeline stages."""

import csv
import os
import tempfile
from pathlib import Path


def read_manifest(path):
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as manifest_file:
        reader = csv.DictReader(manifest_file)
        if not reader.fieldnames:
            raise ValueError(f"Manifest has no header: {path}")
        rows = list(reader)
        columns = list(reader.fieldnames)
    return rows, columns


def write_manifest(path, rows, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            writer = csv.DictWriter(
                temporary_file,
                fieldnames=columns,
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def require_columns(columns, required, path):
    missing = [column for column in required if column not in columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")


def ensure_unique_fragment_ids(rows, path):
    seen = set()
    duplicates = set()
    for row in rows:
        fragment_id = row.get("fragment_id", "").strip()
        if fragment_id in seen:
            duplicates.add(fragment_id)
        seen.add(fragment_id)
    if duplicates:
        examples = ", ".join(sorted(duplicates)[:5])
        raise ValueError(f"Duplicate fragment_id values in {path}: {examples}")