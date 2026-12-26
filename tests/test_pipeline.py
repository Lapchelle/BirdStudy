import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bird_pipeline.config import EXPECTED_CONFIG, MANIFEST_COLUMNS
from bird_pipeline.features import log_mel_spectrogram
from bird_pipeline.manifest import read_manifest, write_manifest
from bird_pipeline.audio import write_wav
from balance_dataset import balance_dataset
from cut_fragments import cut_fragments
from generate_spectrograms import generate_spectrograms
from split_dataset import split_dataset
from sync_labelstudio import extract_choice, sync_annotations
from validate_dataset import validate_dataset


class PipelineTests(unittest.TestCase):
    def test_log_mel_shape_and_values(self):
        samples = np.zeros(round(EXPECTED_CONFIG["sample_rate"] * 2.5), dtype=np.float32)
        result = log_mel_spectrogram(samples)
        self.assertEqual(result.shape, (128, 216))
        self.assertTrue(np.isfinite(result).all())

    def test_label_studio_choice_formats(self):
        self.assertEqual(
            extract_choice(
                {"annotations.result": '[{"from_name":"label_l1","value":{"choices":["bird"]}}]'},
                "label_l1",
            ),
            "bird",
        )
        self.assertEqual(
            extract_choice({"annotations.result.fragment_type": '["dense"]'}, "fragment_type"),
            "dense",
        )
        self.assertEqual(
            extract_choice(
                {"annotations": '[{"result":[{"from_name":"label_l1","value":{"choices":["no_bird"]}}]}]'},
                "label_l1",
            ),
            "no_bird",
        )

    def test_sync_preserves_manifest_columns_and_unannotated_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "manifest.csv"
            export = root / "export.csv"
            rows = [
                {**dict.fromkeys(MANIFEST_COLUMNS, ""), "fragment_id": "one.wav", "source_file": "one", "custom": "keep"},
                {**dict.fromkeys(MANIFEST_COLUMNS, ""), "fragment_id": "two.wav", "source_file": "two"},
            ]
            columns = MANIFEST_COLUMNS + ["custom"]
            write_manifest(manifest, rows, columns)
            with export.open("w", encoding="utf-8", newline="") as export_file:
                writer = csv.DictWriter(export_file, fieldnames=["data.fragment_id", "annotations.result"])
                writer.writeheader()
                writer.writerow({"data.fragment_id": "one.wav", "annotations.result": '[{"from_name":"label_l1","value":{"choices":["bird"]}},{"from_name":"fragment_type","value":{"choices":["dense"]}}]'})
            sync_annotations(manifest, export)
            updated, updated_columns = read_manifest(manifest)
            self.assertEqual(updated_columns, columns)
            self.assertEqual(updated[0]["label"], "bird")
            self.assertEqual(updated[0]["fragment_type"], "dense")
            self.assertEqual(updated[0]["custom"], "keep")
            self.assertEqual(updated[1]["label"], "")

    def test_sync_reads_bird_presence_and_bird_type_columns(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "manifest.csv"
            export = root / "export.csv"
            rows = [
                {**dict.fromkeys(MANIFEST_COLUMNS, ""), "fragment_id": "bird.wav"},
                {**dict.fromkeys(MANIFEST_COLUMNS, ""), "fragment_id": "no_bird.wav"},
            ]
            write_manifest(manifest, rows, MANIFEST_COLUMNS)
            with export.open("w", encoding="utf-8", newline="") as export_file:
                writer = csv.DictWriter(
                    export_file,
                    fieldnames=["fragment_id", "label", "fragment_type", "bird_presence", "bird_type"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "fragment_id": "bird.wav",
                        "label": "",
                        "fragment_type": "",
                        "bird_presence": "bird",
                        "bird_type": "sparse",
                    }
                )
                writer.writerow(
                    {
                        "fragment_id": "no_bird.wav",
                        "label": "",
                        "fragment_type": "",
                        "bird_presence": "no_bird",
                        "bird_type": "",
                    }
                )

            sync_annotations(manifest, export)
            updated, _ = read_manifest(manifest)
            self.assertEqual(updated[0]["label"], "bird")
            self.assertEqual(updated[0]["fragment_type"], "sparse")
            self.assertEqual(updated[1]["label"], "no_bird")
            self.assertEqual(updated[1]["fragment_type"], "")

    def test_split_is_deterministic_source_level_and_field_only_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "manifest.csv"
            rows = []
            for source in [f"recording_{i}" for i in range(10)] + ["field_001"]:
                for index in range(2):
                    rows.append(
                        {
                            **dict.fromkeys(MANIFEST_COLUMNS, ""),
                            "fragment_id": f"{source}_{index}.wav",
                            "source_file": source,
                        }
                    )
            write_manifest(manifest, rows, MANIFEST_COLUMNS)
            split_dataset(manifest, seed=7)
            first, _ = read_manifest(manifest)
            split_dataset(manifest, seed=7)
            second, _ = read_manifest(manifest)
            self.assertEqual([row["split"] for row in first], [row["split"] for row in second])
            by_source = {}
            for row in first:
                by_source.setdefault(row["source_file"], set()).add(row["split"])
            self.assertEqual(by_source["field_001"], {"test"})
            self.assertTrue(all(len(splits) == 1 for splits in by_source.values()))

    def test_balance_dataset_creates_valid_deterministic_subset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_spectrograms = root / "source_spectrograms"
            source_spectrograms.mkdir()
            (source_spectrograms / "window_config.json").write_text(
                json.dumps(EXPECTED_CONFIG), encoding="utf-8"
            )
            rows = []
            fragment_index = 0
            for fragment_type in ("dense", "sparse", "truncated"):
                for _ in range(3):
                    fragment_id = f"fragment_{fragment_index:02d}.wav"
                    rows.append(
                        {
                            **dict.fromkeys(MANIFEST_COLUMNS, ""),
                            "fragment_id": fragment_id,
                            "source_file": f"recording_{fragment_index}",
                            "duration_sec": "2.5",
                            "label": "bird",
                            "fragment_type": fragment_type,
                            "split": "train",
                            "window_config": json.dumps(EXPECTED_CONFIG),
                        }
                    )
                    np.save(source_spectrograms / f"fragment_{fragment_index:02d}.npy", np.zeros((128, 216)))
                    fragment_index += 1
            for _ in range(6):
                fragment_id = f"fragment_{fragment_index:02d}.wav"
                rows.append(
                    {
                        **dict.fromkeys(MANIFEST_COLUMNS, ""),
                        "fragment_id": fragment_id,
                        "source_file": f"recording_{fragment_index}",
                        "duration_sec": "2.5",
                        "label": "no_bird",
                        "split": "train",
                        "window_config": json.dumps(EXPECTED_CONFIG),
                    }
                )
                np.save(source_spectrograms / f"fragment_{fragment_index:02d}.npy", np.zeros((128, 216)))
                fragment_index += 1
            rows.append(
                {
                    **dict.fromkeys(MANIFEST_COLUMNS, ""),
                    "fragment_id": "unsure.wav",
                    "source_file": "unsure_recording",
                    "duration_sec": "2.5",
                    "label": "unsure",
                    "split": "train",
                    "window_config": json.dumps(EXPECTED_CONFIG),
                }
            )
            np.save(source_spectrograms / "unsure.npy", np.zeros((128, 216)))

            source_manifest = root / "manifest.csv"
            write_manifest(source_manifest, rows, MANIFEST_COLUMNS)
            output_manifest = root / "manifest_balanced.csv"
            output_spectrograms = root / "spectrograms_balanced"
            selected = balance_dataset(
                source_manifest,
                source_spectrograms,
                output_manifest,
                output_spectrograms,
                per_class=5,
                seed=7,
            )
            repeated = balance_dataset(
                source_manifest,
                source_spectrograms,
                root / "manifest_balanced_repeat.csv",
                root / "spectrograms_balanced_repeat",
                per_class=5,
                seed=7,
            )

            self.assertEqual(len(selected), 10)
            self.assertEqual(
                [row["fragment_id"] for row in selected],
                [row["fragment_id"] for row in repeated],
            )
            self.assertEqual(
                {row["fragment_type"] for row in selected if row["label"] == "bird"},
                {"dense", "sparse", "truncated"},
            )
            with redirect_stdout(io.StringIO()):
                self.assertTrue(validate_dataset(output_manifest, output_spectrograms))
            self.assertEqual(len(list(source_spectrograms.glob("*.npy"))), 16)

    def test_cut_fragments_writes_manifest_and_fixed_windows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / "raw"
            source_dir.mkdir()
            (source_dir / "sample.mp3").write_bytes(b"mock audio")
            samples = np.ones(round(6.5 * 22050), dtype=np.float32) * 0.25
            with patch("cut_fragments.decode_audio", return_value=samples):
                cut_fragments(source_dir, root / "fragments", root / "manifest.csv")
            rows, columns = read_manifest(root / "manifest.csv")
            self.assertEqual(columns, MANIFEST_COLUMNS)
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(abs(float(row["duration_sec"]) - 2.5) < 1e-8 for row in rows))
            self.assertTrue(all((root / "fragments" / row["fragment_id"]).is_file() for row in rows))

    def test_spectrogram_generation_and_dataset_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fragments_dir = root / "fragments"
            spectrogram_dir = root / "spectrograms"
            fragments_dir.mkdir()
            rows = []
            samples = np.zeros(round(EXPECTED_CONFIG["sample_rate"] * 2.5), dtype=np.float32)
            for index in range(20):
                is_bird = index < 10
                source_file = f"field_{index}" if 10 <= index < 12 else f"recording_{index}"
                fragment_id = f"fragment_{index:02d}.wav"
                fragment_type = ""
                if is_bird:
                    fragment_type = "dense" if index < 4 else "sparse" if index < 8 else "truncated"
                row = {
                    **dict.fromkeys(MANIFEST_COLUMNS, ""),
                    "fragment_id": fragment_id,
                    "source_file": source_file,
                    "duration_sec": "2.5",
                    "label": "bird" if is_bird else "no_bird",
                    "fragment_type": fragment_type,
                    "split": "test" if source_file.startswith("field_") else "train",
                    "window_config": json.dumps(EXPECTED_CONFIG),
                }
                rows.append(row)
                write_wav(fragments_dir / fragment_id, samples, EXPECTED_CONFIG["sample_rate"])

            manifest = root / "manifest.csv"
            write_manifest(manifest, rows, MANIFEST_COLUMNS)
            generate_spectrograms(fragments_dir, spectrogram_dir, manifest)
            with redirect_stdout(io.StringIO()):
                self.assertTrue(validate_dataset(manifest, spectrogram_dir))
                for missing_label in ("bird", "no_bird"):
                    with self.subTest(missing_label=missing_label):
                        incomplete_rows = [dict(row) for row in rows]
                        for row in incomplete_rows:
                            if row["label"] == missing_label:
                                row["label"] = ""
                                row["fragment_type"] = ""
                        write_manifest(manifest, incomplete_rows, MANIFEST_COLUMNS)
                        output = io.StringIO()
                        with redirect_stdout(output):
                            self.assertFalse(validate_dataset(manifest, spectrogram_dir))
                        self.assertIn(
                            "Both bird and no_bird labels are required for balance validation",
                            output.getvalue(),
                        )

                write_manifest(manifest, rows, MANIFEST_COLUMNS)
                rows[10]["split"] = ""
                write_manifest(manifest, rows, MANIFEST_COLUMNS)
                self.assertFalse(validate_dataset(manifest, spectrogram_dir))


if __name__ == "__main__":
    unittest.main()