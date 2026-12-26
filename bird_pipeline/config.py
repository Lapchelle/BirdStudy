"""Shared audio window and log-mel configuration."""

SAMPLE_RATE = 22050
WINDOW_SEC = 2.5
STEP_SEC = 2.0
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128
FMIN = 20.0
FMAX = SAMPLE_RATE / 2
SILENCE_RMS_THRESHOLD = 1e-4

EXPECTED_CONFIG = {
    "sample_rate": SAMPLE_RATE,
    "window_sec": WINDOW_SEC,
    "step_sec": STEP_SEC,
    "n_fft": N_FFT,
    "hop_length": HOP_LENGTH,
    "n_mels": N_MELS,
    "fmin": FMIN,
    "fmax": FMAX,
    "power": 2.0,
    "log_scale": "10*log10",
    "center": True,
}

MANIFEST_COLUMNS = [
    "fragment_id",
    "source_file",
    "start_ms",
    "duration_sec",
    "rms",
    "label",
    "fragment_type",
    "split",
    "window_config",
]

VALID_LABELS = {"bird", "no_bird", "unsure"}
VALID_FRAGMENT_TYPES = {"dense", "sparse", "truncated"}