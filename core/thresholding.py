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


def spectral_threshold(image: np.ndarray, levels: int) -> np.ndarray:
    hist = histogram(image)
    total_pixels = image.size

    if levels < 2 or levels > 256:
        raise ValueError("levels must be between 2 and 256")

    # Calculate cumulative histogram and cumulative intensity sums
    cumulative_count = np.cumsum(hist)
    cumulative_sum = np.cumsum(np.arange(256) * hist)

    total_sum = cumulative_sum[-1]
    best_variance = -1
    best_thresholds = None

    # Number of thresholds = number of classes - 1
    from itertools import combinations

    for thresholds in combinations(range(255), levels - 1):

        class_bounds = (-1,) + thresholds + (255,)
        total_variance = 0
        valid = True

        # Calculate between-class variance for all classes
        for i in range(levels):
            start = class_bounds[i] + 1
            end = class_bounds[i + 1]

            count = cumulative_count[end]
            intensity_sum = cumulative_sum[end]

            if start > 0:
                count -= cumulative_count[start - 1]
                intensity_sum -= cumulative_sum[start - 1]

            if count == 0:
                valid = False
                break

            weight = count / total_pixels
            mean = intensity_sum / count
            global_mean = total_sum / total_pixels

            total_variance += weight * (mean - global_mean) ** 2

        if valid and total_variance > best_variance:
            best_variance = total_variance
            best_thresholds = thresholds

    if best_thresholds is None:
        raise ValueError("Could not find valid thresholds for this image")

    # Assign an intensity level to each class
    class_values = np.linspace(0, 255, levels).astype(np.uint8)

    result = np.digitize(image, bins=best_thresholds)

    return class_values[result]