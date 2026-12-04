"""Member 2's algorithms: global grayscale thresholding.

Implement the functions below only; retain their names and return contracts so
the GUI integration remains unchanged.
"""
from __future__ import annotations

import numpy as np

def histogram(image: np.ndarray) -> np.ndarray:
    histogram = np.bincount(image.ravel(), minlength=256)
    return histogram

def optimal_threshold(image: np.ndarray,max_iter) -> np.ndarray:
    threshold = np.mean(image)
    result=image.copy()
    for _ in range(max_iter):
        lower = result[result < threshold]
        upper = result[result >= threshold]
        mean_lower = np.mean(lower) if len(lower) > 0 else 0
        mean_upper = np.mean(upper) if len(upper) > 0 else 0
        new_T = (mean_lower + mean_upper) / 2
        if abs(new_T - threshold) < 1e-5:
            break
        threshold = new_T
    for i in range(result.shape[0]):
        for j in range(result.shape[1]):
            if result[i][j] > threshold:
                result[i][j] = 255
            else:
                result[i][j] = 0
    return result



def otsu_threshold(image: np.ndarray) -> np.ndarray:
    hist = histogram(image)
    total_pixels = image.size
    best_variance = 0
    optimal_threshold_value = 0
    for threshold in range(256):
        weight_background = np.sum(hist[:threshold+1]) / total_pixels
        weight_foreground = np.sum(hist[threshold+1:]) / total_pixels
        if weight_background == 0 or weight_foreground == 0:
            continue
        mean_background = np.sum(np.arange(threshold+1) * hist[:threshold+1]) / np.sum(hist[:threshold+1])
        mean_foreground = np.sum(np.arange(threshold+1, 256) * hist[threshold+1:]) / np.sum(hist[threshold+1:])
        between_class_variance = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2
        if between_class_variance > best_variance:
            best_variance = between_class_variance
            optimal_threshold_value = threshold
    result = np.where(image > optimal_threshold_value, 255, 0).astype(np.uint8)
    return result


def spectral_threshold(image: np.ndarray, levels: int = 3) -> np.ndarray:
    """Return a multi-level thresholded image; `levels` must exceed two."""
    pass

