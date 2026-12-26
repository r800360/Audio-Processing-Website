"""STFT noise reduction with an estimated background spectrum and soft gains."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _channel(signal, size, step):
    # Center the first window on sample zero. The extra hop covers the last
    # incomplete frame, so the inverse transform can use exactly the input length.
    half = size // 2
    padded = np.pad(signal, (half, half + step), mode="reflect")
    frames = sliding_window_view(padded, size)[::step]
    window = np.hanning(size).astype(np.float32)
    spectrum = np.fft.rfft(frames * window, axis=1)
    power = np.square(np.abs(spectrum))

    # At a noise-only bin, power is approximately exponentially distributed.
    # Estimate its mean from the lower fifth, even if speech starts immediately.
    noise = np.quantile(power, 0.20, axis=0).astype(np.float32) / np.float32(-np.log(0.8))
    # A sustained tone could otherwise be learned as background. Cap narrow
    # peaks against their neighbours, leaving broad hiss in the estimate.
    local = np.median(sliding_window_view(np.pad(noise, 8, mode="reflect"), 17), axis=1)
    noise = np.minimum(noise, 2.0 * local) + 1e-15

    # Smooth the gain across time and frequency to avoid isolated ringing bins.
    extended = np.pad(power, ((1, 1), (0, 0)), mode="edge")
    smoothed = (extended[:-2] + 2 * power + extended[2:]) * 0.25
    ratio = smoothed / noise
    gain = 0.12 + 0.88 * np.square(ratio) / (np.square(ratio) + 10.0)
    gain[:, 1:-1] = 0.15 * gain[:, :-2] + 0.70 * gain[:, 1:-1] + 0.15 * gain[:, 2:]
    recovered = np.fft.irfft(spectrum * gain, n=size, axis=1).astype(np.float32)

    total = np.zeros_like(padded)
    weights = np.zeros_like(padded)
    # Frames in each group are disjoint. Accumulate groups with a single
    # contiguous addition each, then compensate for the analysis/synthesis windows.
    for offset in range(size // step):
        group = recovered[offset::size // step]
        start = offset * step
        target = slice(start, start + group.size)
        total[target] += (group * window).reshape(-1)
        weights[target].reshape(-1, size)[:] += window * window
    valid = slice(half, half + len(signal))
    return total[valid] / np.maximum(weights[valid], 1e-8)


def reduce_noise(samples, rate):
    """Return float32 audio with the original channel count, length and timing."""
    size = 2 ** round(np.log2(rate * 0.036))
    channels = [_channel(ch, size, size // 4) for ch in samples.T]
    return np.clip(np.column_stack(channels), -1, 1)
