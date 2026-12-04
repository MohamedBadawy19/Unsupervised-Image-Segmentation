"""Member 3's algorithms: local thresholding and clustering.

Every function accepts an uint8 grayscale `(H, W)` or RGB `(H, W, 3)` image
and should return an image array suitable for display in the GUI.
"""
from __future__ import annotations

import numpy as np


def local_threshold(image: np.ndarray, window_size: int = 31) -> np.ndarray:
    """Return a locally thresholded binary image."""
    pass


def kmeans_segmentation(image: np.ndarray, clusters: int = 3) -> np.ndarray:
    """Return a color or grayscale image segmented with k-means."""
    pass


def mean_shift_segmentation(image: np.ndarray, bandwidth: float = 25.0) -> np.ndarray:
    """Return a color or grayscale image segmented with mean shift."""
    pass

