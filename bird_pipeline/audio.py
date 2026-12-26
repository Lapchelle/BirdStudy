"""Audio decoding and WAV serialization helpers."""

import wave
from pathlib import Path

import numpy as np


def decode_audio(path, sample_rate):
    """Decode an MP3 or WAV file to mono float32 samples at the target rate."""
    try:
        import miniaudio
    except ImportError as error:
        raise RuntimeError(
            "Audio decoding requires miniaudio; install project requirements first."
        ) from error

    try:
        decoded = miniaudio.decode_file(
            str(path),
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=sample_rate,
        )
    except Exception as error:
        raise ValueError(f"Could not decode audio file {path}: {error}") from error
    return np.frombuffer(decoded.samples, dtype=np.float32).copy()


def write_wav(path, samples, sample_rate):
    samples = np.asarray(samples, dtype=np.float32)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def read_wav(path, expected_sample_rate):
    """Read a PCM WAV as mono float32 samples; generated fragments are 16-bit."""
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        raw = wav_file.readframes(frame_count)

    if sample_rate != expected_sample_rate:
        raise ValueError(
            f"{path} uses {sample_rate} Hz, expected {expected_sample_rate} Hz"
        )
    if sample_width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128) / 128
    elif sample_width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    elif sample_width == 3:
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        values = (
            octets[:, 0].astype(np.int32)
            | (octets[:, 1].astype(np.int32) << 8)
            | (octets[:, 2].astype(np.int32) << 16)
        )
        values = np.where(values & 0x800000, values - 0x1000000, values)
        samples = values.astype(np.float32) / 8388608
    elif sample_width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648
    else:
        raise ValueError(f"Unsupported PCM sample width ({sample_width} bytes): {path}")

    if channels < 1 or samples.size % channels:
        raise ValueError(f"Invalid channel data in WAV file: {path}")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples.astype(np.float32, copy=False)