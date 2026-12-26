"""Cut mono 2.5-second windows from source audio and create the manifest."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from bird_pipeline.audio import decode_audio, write_wav
from bird_pipeline.config import (
    EXPECTED_CONFIG,
    MANIFEST_COLUMNS,
    SAMPLE_RATE,
    SILENCE_RMS_THRESHOLD,
    STEP_SEC,
    WINDOW_SEC,
)
from bird_pipeline.manifest import write_manifest


def _source_ids(audio_files, input_dir):
    bases = {}
    for path in audio_files:
        normalized = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")
        bases.setdefault(normalized or "audio", []).append(path)

    result = {}
    for base, paths in bases.items():
        for path in paths:
            if len(paths) == 1:
                result[path] = base
            else:
                relative = path.relative_to(input_dir).as_posix().encode("utf-8")
                suffix = hashlib.sha1(relative).hexdigest()[:8]
                result[path] = f"{base}_{suffix}"
    return result


def cut_fragments(input_dir, output_dir, manifest_path):
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    manifest_path = Path(manifest_path).resolve()
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    if output_dir == input_dir or input_dir in output_dir.parents:
        raise ValueError("Output directory must not be inside the input directory")

    audio_files = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".mp3", ".wav"}
    )
    if not audio_files:
        raise ValueError(f"No MP3 or WAV files found in {input_dir}")

    source_ids = _source_ids(audio_files, input_dir)
    window_samples = round(WINDOW_SEC * SAMPLE_RATE)
    step_samples = round(STEP_SEC * SAMPLE_RATE)
    rows = []
    too_short = 0
    silent = 0

    for audio_path in audio_files:
        samples = decode_audio(audio_path, SAMPLE_RATE)
        source_id = source_ids[audio_path]
        if samples.size < window_samples:
            too_short += 1
            continue

        for window_index, start in enumerate(range(0, samples.size - window_samples + 1, step_samples)):
            fragment = samples[start : start + window_samples]
            rms = float((fragment.astype("float64") ** 2).mean() ** 0.5)
            if rms < SILENCE_RMS_THRESHOLD:
                silent += 1
                continue

            start_ms = round(start * 1000 / SAMPLE_RATE)
            fragment_id = f"{source_id}_{window_index:04d}_{start_ms}ms.wav"
            write_wav(output_dir / fragment_id, fragment, SAMPLE_RATE)
            rows.append(
                {
                    "fragment_id": fragment_id,
                    "source_file": source_id,
                    "start_ms": start_ms,
                    "duration_sec": WINDOW_SEC,
                    "rms": f"{rms:.8f}",
                    "label": "",
                    "fragment_type": "",
                    "split": "",
                    "window_config": json.dumps(
                        EXPECTED_CONFIG, sort_keys=True, separators=(",", ":")
                    ),
                }
            )

    write_manifest(manifest_path, rows, MANIFEST_COLUMNS)
    print(
        f"Created {len(rows)} fragments from {len(audio_files)} source files; "
        f"skipped {too_short} short recordings and {silent} silent windows."
    )
    print(f"Manifest: {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Directory containing MP3/WAV recordings")
    parser.add_argument("--output", required=True, help="Directory for generated WAV fragments")
    parser.add_argument("--manifest", help="Manifest path (default: <output>/manifest_fragments.csv)")
    args = parser.parse_args()
    manifest_path = args.manifest or str(Path(args.output) / "manifest_fragments.csv")
    cut_fragments(args.input, args.output, manifest_path)


if __name__ == "__main__":
    main()