"""Segmentation algorithm contracts.

Team members should replace each `pass` statement with their implementation.
All image arrays use uint8 grayscale `(H, W)` or RGB `(H, W, 3)` format.
"""
from __future__ import annotations

import numpy as np


def optimal_threshold(image: np.ndarray) -> np.ndarray:
    """Return a binary image using iterative optimal thresholding."""
    pass


def otsu_threshold(image: np.ndarray) -> np.ndarray:
    """Return a binary image using Otsu thresholding."""
    pass


def spectral_threshold(image: np.ndarray, levels: int = 3) -> np.ndarray:
    """Return a multi-level thresholded image (levels must be greater than two)."""
    pass


def local_threshold(image: np.ndarray, window_size: int = 31) -> np.ndarray:
    """Return a locally thresholded binary image."""
    pass


def kmeans_segmentation(image: np.ndarray, clusters: int = 3) -> np.ndarray:
    """Return an image segmented with k-means clustering."""
    pass


def region_growing(image: np.ndarray, seed_x: int, seed_y: int, threshold: int = 15) -> np.ndarray:
    """Return a region-growing mask from the supplied seed and similarity threshold."""
    pass


def agglomerative_segmentation(image: np.ndarray, clusters: int = 3) -> np.ndarray:
    """Return an image segmented with agglomerative clustering."""
    pass


def mean_shift_segmentation(image: np.ndarray, bandwidth: float = 25.0) -> np.ndarray:
    """Return an image segmented with mean-shift clustering."""
    pass

