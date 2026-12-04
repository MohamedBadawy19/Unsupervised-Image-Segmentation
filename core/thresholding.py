"""Member 2's algorithms: global grayscale thresholding.

Implement the functions below only; retain their names and return contracts so
the GUI integration remains unchanged.
"""
from __future__ import annotations

import numpy as np


def optimal_threshold(image: np.ndarray) -> np.ndarray:
    """Return a binary grayscale image using iterative optimal thresholding."""
    pass


def otsu_threshold(image: np.ndarray) -> np.ndarray:
    """Return a binary grayscale image using Otsu thresholding."""
    pass


def spectral_threshold(image: np.ndarray, levels: int = 3) -> np.ndarray:
    """Return a multi-level thresholded image; `levels` must exceed two."""
    pass

