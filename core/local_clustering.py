"""Member 3's algorithms: local thresholding and clustering.

Every function accepts a uint8 grayscale `(H, W)` or RGB `(H, W, 3)` image.
GUI-facing functions (`local_threshold`, `kmeans_segmentation`,
`mean_shift_segmentation`) return a single uint8 `np.ndarray` for display,
while `kmeans_segment` and `mean_shift_segment` return `(segmented_image, label_map)`.
"""
from __future__ import annotations

import cv2
import numpy as np


def _validate_image(image: np.ndarray) -> np.ndarray:
    """Validate that `image` is a non-empty 2D grayscale or 3D RGB uint8 array."""
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy.ndarray")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {image.shape}")
    if image.ndim == 3 and image.shape[2] not in (3, 4):
        raise ValueError(f"Expected 3 or 4 channels for color image, got {image.shape[2]}")

    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    return image


def local_threshold(
    image: np.ndarray,
    block_size: int = 35,
    method: str = "mean",
    C: float = 5.0,
    *,
    window_size: int | None = None,
) -> np.ndarray:
    """Compute a binary uint8 (0/255) image using local adaptive thresholding.

    For each pixel, a local threshold is estimated from its `(k, k)`
    neighborhood (`mean` box filter or `gaussian` weighted filter) minus `C`.
    Pixels strictly greater than the local threshold are set to 255; others to 0.

    Parameters
    ----------
    image:
        Grayscale `(H, W)` or RGB `(H, W, 3)` uint8 image. Color inputs are
        converted to grayscale automatically.
    block_size:
        Odd neighborhood size `>= 3` (even values are rounded up by 1).
    method:
        Neighborhood weighting method: `"mean"` or `"gaussian"`.
    C:
        Constant subtracted from the local neighborhood average.
    window_size:
        Optional alias for `block_size` used by the GUI sidebar.
    """
    img = _validate_image(image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img

    k = int(window_size if window_size is not None else block_size)
    if k < 3:
        raise ValueError(f"block_size/window_size must be >= 3, got {k}")
    if k % 2 == 0:
        # Adaptive neighborhood filters require an odd kernel size.
        k += 1

    method_norm = method.strip().lower()
    if method_norm not in ("mean", "gaussian"):
        raise ValueError(f"method must be 'mean' or 'gaussian', got {method!r}")

    # Step 1: Estimate the local background intensity for every pixel.
    gray_f = gray.astype(np.float32)
    if method_norm == "mean":
        local_mean = cv2.blur(gray_f, (k, k), borderType=cv2.BORDER_REFLECT_101)
    else:
        local_mean = cv2.GaussianBlur(gray_f, (k, k), sigmaX=0, borderType=cv2.BORDER_REFLECT_101)

    # Step 2: Threshold each pixel against (local_mean - C).
    binary = np.where(gray_f > (local_mean - float(C)), 255, 0).astype(np.uint8)
    return binary


def kmeans_segment(
    image: np.ndarray,
    k: int = 3,
    max_iter: int = 100,
    attempts: int = 10,
    use_spatial: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment a grayscale or RGB image using K-Means clustering.

    Parameters
    ----------
    image:
        Grayscale `(H, W)` or RGB `(H, W, 3)` uint8 image.
    k:
        Number of clusters (`>= 1`).
    max_iter:
        Maximum K-Means iterations (`>= 1`).
    attempts:
        Number of restarts with different initializations (`>= 1`).
    use_spatial:
        If True, append normalized `(x, y)` coordinates to the feature vector
        so spatially coherent regions are favored.

    Returns
    -------
    segmented_image:
        `uint8` image of the same shape as `image`, with each pixel replaced by
        its cluster center intensity/color.
    label_map:
        `int32` array of shape `(H, W)` containing cluster IDs in `0..k-1`.
    """
    img = _validate_image(image)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if attempts < 1:
        raise ValueError(f"attempts must be >= 1, got {attempts}")

    h, w = img.shape[:2]
    is_gray = img.ndim == 2

    # Step 1: Build per-pixel feature vectors (intensity or RGB, float32).
    color_features = img.reshape(-1, 1 if is_gray else 3).astype(np.float32)

    if use_spatial:
        # Scale (x, y) to [0, 255] so spatial distance matches intensity scale.
        ys, xs = np.mgrid[0:h, 0:w]
        x_norm = (xs.ravel().astype(np.float32) / max(w - 1, 1)) * 255.0
        y_norm = (ys.ravel().astype(np.float32) / max(h - 1, 1)) * 255.0
        features = np.column_stack([color_features, x_norm, y_norm]).astype(np.float32)
    else:
        features = color_features

    # Clamp k to the number of pixels to avoid OpenCV errors on tiny images.
    effective_k = min(int(k), features.shape[0])

    # Step 2: Run OpenCV K-Means with k-means++ initialization.
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, int(max_iter), 1.0)
    _, labels, centers = cv2.kmeans(
        features,
        effective_k,
        None,
        criteria,
        int(attempts),
        cv2.KMEANS_PP_CENTERS,
    )

    # Step 3: Map each pixel to its cluster center color/intensity.
    label_map = labels.reshape(h, w).astype(np.int32)
    color_dim = 1 if is_gray else 3
    center_colors = np.clip(centers[:, :color_dim], 0, 255).astype(np.uint8)
    segmented_flat = center_colors[labels.ravel()]
    segmented_image = segmented_flat.reshape(h, w) if is_gray else segmented_flat.reshape(h, w, 3)

    return segmented_image, label_map


def kmeans_segmentation(
    image: np.ndarray,
    clusters: int = 3,
    max_iter: int = 100,
    attempts: int = 10,
    use_spatial: bool = False,
) -> np.ndarray:
    """GUI-compatible wrapper returning the K-Means segmented uint8 image."""
    segmented, _ = kmeans_segment(
        image,
        k=clusters,
        max_iter=max_iter,
        attempts=attempts,
        use_spatial=use_spatial,
    )
    return segmented


def mean_shift_segment(
    image: np.ndarray,
    bandwidth: float | None = None,
    spatial_radius: float = 15.0,
    color_radius: float = 25.0,
    max_dim: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment a grayscale or RGB image using Mean Shift filtering.

    Large images (longest side > `max_dim`) are downscaled internally for speed,
    clustered via `cv2.pyrMeanShiftFiltering`, and mapped back to full size.

    Parameters
    ----------
    image:
        Grayscale `(H, W)` or RGB `(H, W, 3)` uint8 image.
    bandwidth:
        Optional color bandwidth; when provided, overrides `color_radius`.
    spatial_radius:
        Spatial window radius (`sp`) in pixels (`> 0`).
    color_radius:
        Color/intensity window radius (`sr`) (`> 0`).
    max_dim:
        Maximum working dimension before internal downscaling (`>= 32`).

    Returns
    -------
    segmented_image:
        `uint8` image of the same shape as `image`, with each pixel replaced by
        its mode color/intensity.
    label_map:
        `int32` array of shape `(H, W)` with integer cluster labels.
    """
    img = _validate_image(image)
    sr = float(bandwidth) if bandwidth is not None else float(color_radius)
    sp = float(spatial_radius)
    if sp <= 0:
        raise ValueError(f"spatial_radius must be > 0, got {sp}")
    if sr <= 0:
        raise ValueError(f"color_radius/bandwidth must be > 0, got {sr}")
    if max_dim < 32:
        raise ValueError(f"max_dim must be >= 32, got {max_dim}")

    h, w = img.shape[:2]
    is_gray = img.ndim == 2

    # OpenCV pyrMeanShiftFiltering operates on 3-channel uint8 images.
    work_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if is_gray else img

    # Step 1: Downscale large images so Mean Shift stays interactive.
    scale = min(1.0, float(max_dim) / max(h, w))
    if scale < 1.0:
        small_w = max(1, int(round(w * scale)))
        small_h = max(1, int(round(h * scale)))
        work_small = cv2.resize(work_rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
        sp_scaled = max(1.0, sp * scale)
    else:
        work_small = work_rgb
        sp_scaled = sp

    # Step 2: Shift each pixel toward the nearest density mode in (x, y, color).
    shifted_small = cv2.pyrMeanShiftFiltering(work_small, sp=sp_scaled, sr=sr)

    # Step 3: Assign unique integer labels to distinct mode colors on the working grid.
    flat_modes = shifted_small.reshape(-1, 3)
    unique_colors, inverse = np.unique(flat_modes, axis=0, return_inverse=True)
    small_labels = inverse.reshape(shifted_small.shape[:2]).astype(np.int32)

    # Step 4: Map labels back to the original image resolution if downscaled.
    if scale < 1.0:
        label_map = cv2.resize(
            small_labels, (w, h), interpolation=cv2.INTER_NEAREST
        ).astype(np.int32)
    else:
        label_map = small_labels

    # Reconstruct full-resolution segmented image from mode colors.
    if is_gray:
        gray_modes = unique_colors[:, 0].astype(np.uint8)
        segmented_image = gray_modes[label_map]
    else:
        segmented_image = unique_colors[label_map].astype(np.uint8)

    return segmented_image, label_map


def mean_shift_segmentation(
    image: np.ndarray,
    bandwidth: float = 25.0,
    spatial_radius: float = 15.0,
) -> np.ndarray:
    """GUI-compatible wrapper returning the Mean Shift segmented uint8 image."""
    segmented, _ = mean_shift_segment(
        image,
        bandwidth=bandwidth,
        spatial_radius=spatial_radius,
    )
    return segmented


if __name__ == "__main__":
    import argparse
    import time
    import matplotlib.pyplot as plt

    # Default test image paths (overridable via CLI --gray and --color).
    DEFAULT_GRAY_PATH: str | None = None
    DEFAULT_COLOR_PATH: str | None = None

    parser = argparse.ArgumentParser(description="Demo for Member 3 segmentation algorithms.")
    parser.add_argument("--gray", type=str, default=DEFAULT_GRAY_PATH, help="Path to grayscale medical image.")
    parser.add_argument("--color", type=str, default=DEFAULT_COLOR_PATH, help="Path to color image.")
    parser.add_argument("--no-show", action="store_true", help="Skip matplotlib window display (for headless checks).")
    args = parser.parse_args()

    def _load_or_make_gray(path: str | None) -> np.ndarray:
        if path:
            loaded = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if loaded is None:
                raise FileNotFoundError(f"Could not load grayscale image: {path}")
            return loaded
        # Synthetic MRI-like phantom for out-of-the-box testing.
        h, w = 256, 256
        yy, xx = np.ogrid[:h, :w]
        phantom = np.full((h, w), 18, dtype=np.float32)
        skull = ((xx - 128) ** 2 / 95 ** 2 + (yy - 128) ** 2 / 110 ** 2) <= 1.0
        brain = ((xx - 128) ** 2 / 82 ** 2 + (yy - 128) ** 2 / 95 ** 2) <= 1.0
        lesion = ((xx - 155) ** 2 + (yy - 110) ** 2) <= 22 ** 2
        ventricle = ((xx - 110) ** 2 / 14 ** 2 + (yy - 125) ** 2 / 26 ** 2) <= 1.0
        phantom[skull] = 210
        phantom[brain] = 125
        phantom[ventricle] = 45
        phantom[lesion] = 185
        rng = np.random.default_rng(42)
        phantom += rng.normal(0, 8, size=(h, w))
        return np.clip(phantom, 0, 255).astype(np.uint8)

    def _load_or_make_color(path: str | None) -> np.ndarray:
        if path:
            loaded = cv2.imread(path, cv2.IMREAD_COLOR)
            if loaded is None:
                raise FileNotFoundError(f"Could not load color image: {path}")
            return cv2.cvtColor(loaded, cv2.COLOR_BGR2RGB)
        # Synthetic multi-region RGB image for out-of-the-box testing.
        h, w = 256, 256
        yy, xx = np.mgrid[0:h, 0:w]
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :] = (40, 120, 200)
        img[yy > 140] = (50, 160, 70)
        circle = ((xx - 90) ** 2 + (yy - 90) ** 2) <= 45 ** 2
        img[circle] = (220, 70, 60)
        rect = (xx >= 150) & (xx <= 225) & (yy >= 60) & (yy <= 170)
        img[rect] = (230, 190, 50)
        return img

    gray_img = _load_or_make_gray(args.gray)
    color_img = _load_or_make_color(args.color)

    results = []
    for name, img, is_gray in [("Grayscale (MRI)", gray_img, True), ("Color (RGB)", color_img, False)]:
        t0 = time.perf_counter()
        lt_res = local_threshold(img, block_size=35, method="gaussian", C=5.0)
        t_lt = time.perf_counter() - t0

        t0 = time.perf_counter()
        km_res, km_labels = kmeans_segment(img, k=3, max_iter=100, attempts=10, use_spatial=False)
        t_km = time.perf_counter() - t0

        t0 = time.perf_counter()
        ms_res, ms_labels = mean_shift_segment(img, spatial_radius=15.0, color_radius=25.0)
        t_ms = time.perf_counter() - t0

        print(
            f"[{name}] shape={img.shape} | "
            f"LocalThreshold: {t_lt * 1000:.2f} ms | "
            f"K-Means (k=3): {t_km * 1000:.2f} ms | "
            f"MeanShift ({len(np.unique(ms_labels))} modes): {t_ms * 1000:.2f} ms"
        )
        results.append((name, img, is_gray, lt_res, km_res, ms_res))

    if not args.no_show:
        fig, axes = plt.subplots(2, 4, figsize=(14, 7))
        titles = ["Original", "Local Threshold", "K-Means (k=3)", "Mean Shift"]
        for row, (name, img, is_gray, lt_res, km_res, ms_res) in enumerate(results):
            panels = [img, lt_res, km_res, ms_res]
            for col, panel in enumerate(panels):
                ax = axes[row, col]
                cmap = "gray" if (col == 1 or is_gray) else None
                ax.imshow(panel, cmap=cmap)
                ax.set_title(f"{name}\n{titles[col]}" if col == 0 else titles[col])
                ax.axis("off")
        plt.tight_layout()
        plt.show()
