"""Member 4's algorithms: region-based segmentation."""
from __future__ import annotations

import numpy as np


def region_growing(
    image: np.ndarray, seed_x: int, seed_y: int, threshold: int = 15
) -> np.ndarray:
    """Return a region-growing mask from a seed coordinate and threshold."""
    pass


def agglomerative_segmentation(image: np.ndarray, clusters: int = 3) -> np.ndarray:
    """Return a color or grayscale image segmented with agglomerative clustering."""
    pass

