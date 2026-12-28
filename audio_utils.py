import numpy as np
import sounddevice as sd


def resample_int16(
    samples: np.ndarray,
    source_rate: int,
    target_rate: int
) -> np.ndarray:
    if source_rate == target_rate or samples.size == 0:
        return samples.astype(np.int16, copy=False)

    if source_rate % target_rate == 0:
        step: int = source_rate // target_rate
        return samples[::step].astype(np.int16, copy=False)

    duration: float = samples.shape[0] / float(source_rate)
    target_length: int = max(1, int(round(duration * target_rate)))
    source_times = np.linspace(
        0.0,
        duration,
        num=samples.shape[0],
        endpoint=False
    )
    target_times = np.linspace(
        0.0,
        duration,
        num=target_length,
        endpoint=False
    )
    resampled = np.interp(
        target_times,
        source_times,
        samples.astype(np.float32)
    )
    return np.clip(resampled, -32768, 32767).astype(np.int16)


def to_mono(samples: np.ndarray, channels: int) -> np.ndarray:
    if channels <= 1:
        return samples.astype(np.int16, copy=False)

    frames = samples.reshape(-1, channels).astype(np.float32)
    mixed = frames.mean(axis=1)
    return np.clip(mixed, -32768, 32767).astype(np.int16)


def boost_if_quiet(samples: np.ndarray) -> np.ndarray:
    if samples.size == 0:
        return samples

    peak = int(np.max(np.abs(samples)))
    if peak == 0 or peak >= 8000:
        return samples

    gain = min(8.0, 20000.0 / float(peak))
    boosted = samples.astype(np.float32) * gain
    return np.clip(boosted, -32768, 32767).astype(np.int16)


def rms_level(samples: np.ndarray) -> float:
    if samples.size == 0:
        return 0.0

    values = samples.astype(np.float32)
    return float(np.sqrt(np.mean(values * values)))


def soften_playback(samples: np.ndarray, sample_rate: int, volume: float = 0.55) -> np.ndarray:
    if samples.size == 0:
        return samples.astype(np.int16, copy=False)

    softened = samples.astype(np.float32) * volume
    fade_samples = min(samples.shape[0] // 4, max(1, int(sample_rate * 0.02)))
    fade = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    softened[:fade_samples] *= fade
    softened[-fade_samples:] *= fade[::-1]
    return np.clip(softened, -32768, 32767).astype(np.int16)


def reset_audio() -> None:
    try:
        sd.stop()
    except Exception:
        pass
