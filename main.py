"""Convenient dispatcher for the bird-audio pipeline stages."""

import argparse
import subprocess
import sys
from pathlib import Path


COMMANDS = {
    "cut": "cut_fragments.py",
    "sync-labels": "sync_labelstudio.py",
    "spectrograms": "generate_spectrograms.py",
    "split": "split_dataset.py",
    "validate": "validate_dataset.py",
    "train": "train_nn1.py",
    "quantize": "quantize_nn1.py",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=COMMANDS)
    if argv and argv[0] in COMMANDS:
        script = Path(__file__).with_name(COMMANDS[argv[0]])
        return subprocess.call([sys.executable, str(script), *argv[1:]])

    args = parser.parse_args(argv)
    if not args.stage:
        parser.print_help()
        return 0
    script = Path(__file__).with_name(COMMANDS[args.stage])
    return subprocess.call([sys.executable, str(script), "--help"])


if __name__ == "__main__":
    raise SystemExit(main())
