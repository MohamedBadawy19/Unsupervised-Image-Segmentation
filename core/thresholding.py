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

    # Use dynamic programming instead of enumerating every threshold tuple.
    # A partition's between-class variance differs from sum(count * mean**2)
    # only by a constant, so each intensity interval has score sum**2 / count.
    cumulative_count = np.cumsum(hist)
    cumulative_sum = np.cumsum(np.arange(256) * hist)
    prefix_count = np.concatenate(([0], cumulative_count))
    prefix_sum = np.concatenate(([0], cumulative_sum))

    def interval_score(start: int, end: int) -> float:
        count = prefix_count[end + 1] - prefix_count[start]
        if count == 0:
            return -np.inf
        intensity_sum = prefix_sum[end + 1] - prefix_sum[start]
        intensity_sum = float(intensity_sum)
        return intensity_sum * intensity_sum / float(count)

    # dp[class_count - 1, end] is the best score for partitioning intensities
    # 0..end into class_count non-empty classes. Store split points to rebuild
    # the optimal thresholds after the final class has been considered.
    dp = np.full((levels, 256), -np.inf, dtype=np.float64)
    split_at = np.full((levels, 256), -1, dtype=np.int16)

    for end in range(256):
        dp[0, end] = interval_score(0, end)

    for class_index in range(1, levels):
        # Leave at least one intensity value for each earlier class and this one.
        for end in range(class_index, 256):
            for split in range(class_index, end + 1):
                previous = dp[class_index - 1, split - 1]
                if not np.isfinite(previous):
                    continue
                score = previous + interval_score(split, end)
                if score > dp[class_index, end]:
                    dp[class_index, end] = score
                    split_at[class_index, end] = split

    if not np.isfinite(dp[levels - 1, 255]):
        raise ValueError("Could not find valid thresholds for this image")

    thresholds = [0] * (levels - 1)
    end = 255
    for class_index in range(levels - 1, 0, -1):
        split = int(split_at[class_index, end])
        thresholds[class_index - 1] = split
        end = split - 1

    # Assign an intensity level to each class
    class_values = np.linspace(0, 255, levels).astype(np.uint8)
    result = np.digitize(image, bins=thresholds)
    return class_values[result]
