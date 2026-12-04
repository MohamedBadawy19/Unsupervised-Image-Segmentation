"""Single GUI-to-core dispatch point; no algorithms belong here."""
from __future__ import annotations

import numpy as np

from core import segmentation
from gui.image_io import to_gray


def run_feature(operation: str, image: np.ndarray, params: dict) -> np.ndarray:
    """Dispatch an operation to its intentionally unimplemented core contract."""
    dispatch = {
        "Optimal Threshold": lambda: segmentation.optimal_threshold(to_gray(image)),
        "Otsu": lambda: segmentation.otsu_threshold(to_gray(image)),
        "Spectral Threshold": lambda: segmentation.spectral_threshold(to_gray(image), **params),
        "Local Threshold": lambda: segmentation.local_threshold(to_gray(image), **params),
        "K-Means": lambda: segmentation.kmeans_segmentation(image, **params),
        "Region Growing": lambda: segmentation.region_growing(image, **params),
        "Agglomerative": lambda: segmentation.agglomerative_segmentation(image, **params),
        "Mean Shift": lambda: segmentation.mean_shift_segmentation(image, **params),
    }
    return dispatch[operation]()

