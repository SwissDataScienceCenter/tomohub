"""Display modes: how a Projection is shown. A mode changes only what is drawn, never the data.

counts       raw detector counts (Detector mask filled)
corrected    (p - dark) / (flat - dark): transmission, about 1 where nothing absorbs
attenuation  -ln(transmission), the quantity a reconstruction fits
"""
import numpy as np

MODES = ("counts", "corrected", "attenuation")
FLAT_CHOICES = ("mean", "leading", "trailing")
TRANSMISSION_FLOOR = 1e-3   # as the project's attenuation(): ratio clamped at 1e-3
NET_COUNTS_FLOOR = 0.5      # net signal floored at half a count


def corrected(p: np.ndarray, dark: np.ndarray, flat: np.ndarray) -> np.ndarray:
    num = np.maximum(p.astype(np.float32) - dark, NET_COUNTS_FLOOR)
    den = np.maximum(flat.astype(np.float32) - dark, 1.0)
    return num / den


def attenuation(p: np.ndarray, dark: np.ndarray, flat: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(corrected(p, dark, flat), TRANSMISSION_FLOOR, None)).astype(np.float32)


def apply(mode: str, p: np.ndarray, dark: np.ndarray, flat: np.ndarray) -> np.ndarray:
    if mode == "counts":
        return p.astype(np.float32)
    if mode == "corrected":
        return corrected(p, dark, flat)
    if mode == "attenuation":
        return attenuation(p, dark, flat)
    raise ValueError(f"mode must be one of {MODES}")
