"""Hızlı, vektörleştirilmiş ve deterministik 2B gürültü (fBm, ridged, domain warp) üreteci."""

import numpy as np
import cv2
from .config import make_rng


def value_noise_2d(h: int, w: int, grid_h: int, grid_w: int, rng: np.random.Generator) -> np.ndarray:
    """Kübik interpolasyonlu pürüzsüz 2B değer gürültüsü [0, 1] aralığında."""
    base = rng.random((grid_h + 2, grid_w + 2), dtype=np.float32)
    upscaled = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    mn, mx = float(upscaled.min()), float(upscaled.max())
    if mx > mn:
        upscaled = (upscaled - mn) / (mx - mn)
    return upscaled.astype(np.float32)


def fbm_2d(
    h: int,
    w: int,
    base_freq: int = 6,
    octaves: int = 5,
    lacunarity: float = 2.0,
    persistence: float = 0.5,
    seed: int = 42,
    salt: int = 100,
) -> np.ndarray:
    """Çok oktavlı Fraktal Brownian Hareketi (fBm), [-1, 1] aralığında."""
    rng = make_rng(seed, salt)
    aspect = w / float(h)
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    freq_y = base_freq

    for _ in range(octaves):
        gh = max(2, int(round(freq_y)))
        gw = max(2, int(round(freq_y * aspect)))
        layer = value_noise_2d(h, w, gh, gw, rng) * 2.0 - 1.0
        acc += layer * amp
        amp_sum += amp
        amp *= persistence
        freq_y *= lacunarity

    return (acc / max(amp_sum, 1e-6)).astype(np.float32)


def ridged_fbm_2d(
    h: int,
    w: int,
    base_freq: int = 8,
    octaves: int = 5,
    lacunarity: float = 2.1,
    persistence: float = 0.52,
    seed: int = 42,
    salt: int = 200,
) -> np.ndarray:
    """Sırt (ridge) üreten keskin kıvrımlı gürültü [0, 1] aralığında."""
    rng = make_rng(seed, salt)
    aspect = w / float(h)
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    freq_y = base_freq
    weight = np.ones((h, w), dtype=np.float32)

    for _ in range(octaves):
        gh = max(2, int(round(freq_y)))
        gw = max(2, int(round(freq_y * aspect)))
        n = value_noise_2d(h, w, gh, gw, rng) * 2.0 - 1.0
        ridge = 1.0 - np.abs(n)
        ridge = ridge * ridge
        ridge *= weight
        weight = np.clip(ridge * 1.6, 0.2, 1.0)
        acc += ridge * amp
        amp_sum += amp
        amp *= persistence
        freq_y *= lacunarity

    out = acc / max(amp_sum, 1e-6)
    mn, mx = float(out.min()), float(out.max())
    if mx > mn:
        out = (out - mn) / (mx - mn)
    return out.astype(np.float32)


def domain_warp(
    field: np.ndarray,
    strength: float = 40.0,
    base_freq: int = 5,
    octaves: int = 3,
    seed: int = 42,
    salt: int = 300,
) -> np.ndarray:
    """Alanı pürüzsüz 2B vektör gürültüsü ile büker (kıyı ve sınır doğallığı için)."""
    h, w = field.shape
    dx = fbm_2d(h, w, base_freq=base_freq, octaves=octaves, seed=seed, salt=salt) * strength
    dy = fbm_2d(h, w, base_freq=base_freq, octaves=octaves, seed=seed, salt=salt + 1) * strength

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = np.clip(xx + dx, 0, w - 1)
    map_y = np.clip(yy + dy, 0, h - 1)
    return cv2.remap(field.astype(np.float32), map_x, map_y, interpolation=cv2.INTER_LINEAR)
