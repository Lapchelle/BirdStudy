"""Log-mel spectrogram generation using the shared project configuration."""

import numpy as np

from bird_pipeline.config import EXPECTED_CONFIG


def mel_filterbank(sample_rate, n_fft, n_mels, fmin, fmax):
    def hz_to_mel(frequency):
        return 2595.0 * np.log10(1.0 + frequency / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    frequencies = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * frequencies / sample_rate).astype(int)
    filters = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)

    for index in range(n_mels):
        left, center, right = bins[index : index + 3]
        center = max(center, left + 1)
        right = max(right, center + 1)
        for bin_index in range(max(left, 0), min(center, filters.shape[1])):
            filters[index, bin_index] = (bin_index - left) / (center - left)
        for bin_index in range(max(center, 0), min(right, filters.shape[1])):
            filters[index, bin_index] = (right - bin_index) / (right - center)
    return filters


def log_mel_spectrogram(samples, config=None):
    config = config or EXPECTED_CONFIG
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Expected a non-empty mono audio signal")

    n_fft = int(config["n_fft"])
    hop_length = int(config["hop_length"])
    padded = np.pad(samples, (n_fft // 2, n_fft // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop_length]
    window = np.hanning(n_fft).astype(np.float32)
    spectrum = np.fft.rfft(frames * window, axis=1)
    power_spectrum = (spectrum.real**2 + spectrum.imag**2).astype(np.float32)
    filters = mel_filterbank(
        int(config["sample_rate"]),
        n_fft,
        int(config["n_mels"]),
        float(config["fmin"]),
        float(config["fmax"]),
    )
    mel_power = filters @ power_spectrum.T
    return (10.0 * np.log10(np.maximum(mel_power, 1e-10))).astype(np.float32)