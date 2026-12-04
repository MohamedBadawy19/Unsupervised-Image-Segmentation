"""Single GUI-to-core dispatch point; no algorithms belong here."""
from __future__ import annotations

import numpy as np

from core import local_clustering, region_based, thresholding
from gui.image_io import to_gray


def run_feature(operation: str, image: np.ndarray, params: dict) -> np.ndarray:
    """Dispatch an operation to its intentionally unimplemented core contract."""
    dispatch = {
        "Optimal Threshold": lambda: thresholding.optimal_threshold(to_gray(image), **params),
        "Otsu": lambda: thresholding.otsu_threshold(to_gray(image)),
        "Spectral Threshold": lambda: thresholding.spectral_threshold(to_gray(image), **params),
        "Local Threshold": lambda: local_clustering.local_threshold(to_gray(image), **params),
        "K-Means": lambda: local_clustering.kmeans_segmentation(image, **params),
        "Region Growing": lambda: region_based.region_growing(image, **params),
        "Agglomerative": lambda: region_based.agglomerative_segmentation(image, **params),
        "Mean Shift": lambda: local_clustering.mean_shift_segmentation(image, **params),
    }
    return dispatch[operation]()

