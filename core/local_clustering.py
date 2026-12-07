"""Member 3's algorithms: local thresholding and clustering (from scratch in NumPy).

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


def _box_filter_2d(arr: np.ndarray, k: int) -> np.ndarray:
    """Compute a `(k, k)` mean filter in O(H*W) using separable cumulative sums."""
    pad = k // 2
    padded = np.pad(arr.astype(np.float64), ((pad, pad), (pad, pad)), mode="reflect")

    # Horizontal 1D rolling sum of width k.
    cs_x = np.pad(padded, ((0, 0), (1, 0)), mode="constant", constant_values=0.0).cumsum(axis=1)
    horiz = (cs_x[:, k:] - cs_x[:, :-k]) / float(k)

    # Vertical 1D rolling sum of height k.
    cs_y = np.pad(horiz, ((1, 0), (0, 0)), mode="constant", constant_values=0.0).cumsum(axis=0)
    vert = (cs_y[k:, :] - cs_y[:-k, :]) / float(k)
    return vert.astype(np.float32)


def _gaussian_filter_2d(arr: np.ndarray, k: int) -> np.ndarray:
    """Compute a `(k, k)` Gaussian filter using separable 1D convolution."""
    pad = k // 2
    sigma = 0.3 * ((k - 1) * 0.5 - 1.0) + 0.8
    x = np.arange(k, dtype=np.float32) - (k - 1) / 2.0
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    h, w = arr.shape
    padded = np.pad(arr.astype(np.float32), ((pad, pad), (pad, pad)), mode="reflect")

    # Separable pass 1: horizontal convolution.
    horiz = np.zeros((padded.shape[0], w), dtype=np.float32)
    for i, weight in enumerate(kernel):
        horiz += weight * padded[:, i : i + w]

    # Separable pass 2: vertical convolution.
    out = np.zeros((h, w), dtype=np.float32)
    for i, weight in enumerate(kernel):
        out += weight * horiz[i : i + h, :]
    return out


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
        local_mean = _box_filter_2d(gray_f, k)
    else:
        local_mean = _gaussian_filter_2d(gray_f, k)

    # Step 2: Threshold each pixel against (local_mean - C).
    binary = np.where(gray_f > (local_mean - float(C)), 255, 0).astype(np.uint8)
    return binary


def _kmeans_pp_init(
    features: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Initialize `k` cluster centers using K-Means++ probabilistic seeding."""
    n = features.shape[0]
    centers = np.empty((k, features.shape[1]), dtype=np.float32)

    # Pick the first center uniformly at random.
    first_idx = int(rng.integers(0, n))
    centers[0] = features[first_idx]

    # Track minimum squared distance from each point to the chosen centers.
    min_dist_sq = np.sum((features - centers[0]) ** 2, axis=1)

    for c in range(1, k):
        total = float(min_dist_sq.sum())
        if total <= 0.0:
            next_idx = int(rng.integers(0, n))
        else:
            probs = min_dist_sq / total
            next_idx = int(rng.choice(n, p=probs))
        centers[c] = features[next_idx]
        dist_sq = np.sum((features - centers[c]) ** 2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)

    return centers


def kmeans_segment(
    image: np.ndarray,
    k: int = 3,
    max_iter: int = 100,
    attempts: int = 10,
    use_spatial: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment a grayscale or RGB image using from-scratch K-Means clustering.

    Parameters
    ----------
    image:
        Grayscale `(H, W)` or RGB `(H, W, 3)` uint8 image.
    k:
        Number of clusters (`>= 1`).
    max_iter:
        Maximum K-Means iterations (`>= 1`).
    attempts:
        Number of restarts with different K-Means++ initializations (`>= 1`).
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

    effective_k = min(int(k), features.shape[0])
    feat_norm_sq = np.sum(features ** 2, axis=1, keepdims=True)
    rng = np.random.default_rng(42)

    best_inertia = np.inf
    best_labels: np.ndarray | None = None
    best_centers: np.ndarray | None = None

    # Step 2: Run Lloyd's algorithm `attempts` times and keep the lowest inertia.
    for _ in range(int(attempts)):
        centers = _kmeans_pp_init(features, effective_k, rng)
        labels = np.zeros(features.shape[0], dtype=np.int32)

        for _ in range(int(max_iter)):
            # Assignment step using ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c
            center_norm_sq = np.sum(centers ** 2, axis=1)[None, :]
            dist_sq = np.maximum(
                feat_norm_sq + center_norm_sq - 2.0 * (features @ centers.T),
                0.0,
            )
            labels = np.argmin(dist_sq, axis=1).astype(np.int32)

            # Update step: compute mean of each cluster.
            new_centers = centers.copy()
            for cid in range(effective_k):
                mask = labels == cid
                if np.any(mask):
                    new_centers[cid] = features[mask].mean(axis=0)
                else:
                    # Re-seed empty cluster to the worst-represented pixel.
                    min_d = dist_sq[np.arange(features.shape[0]), labels]
                    new_centers[cid] = features[int(np.argmax(min_d))]

            shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
            centers = new_centers
            if shift < 1e-4:
                break

        inertia = float(np.sum((features - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
            best_centers = centers

    # Step 3: Map each pixel to its best cluster center color/intensity.
    assert best_labels is not None and best_centers is not None
    label_map = best_labels.reshape(h, w).astype(np.int32)
    color_dim = 1 if is_gray else 3
    center_colors = np.clip(np.round(best_centers[:, :color_dim]), 0, 255).astype(np.uint8)
    segmented_flat = center_colors[best_labels]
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
    max_dim: int = 160,
    max_iter: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment a grayscale or RGB image using from-scratch Mean Shift clustering.

    Large images (longest side > `max_dim`) are downscaled internally for speed.
    Sampled seed pixels are shifted toward local density modes within
    `(spatial_radius, color_radius)`, nearby modes are merged, and every pixel
    is assigned to its nearest mode and mapped back to full resolution.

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
    max_iter:
        Maximum mean-shift iterations per seed (`>= 1`).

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

    # Step 1: Downscale large images so pure-NumPy Mean Shift stays fast.
    scale = min(1.0, float(max_dim) / max(h, w))
    if scale < 1.0:
        small_w = max(1, int(round(w * scale)))
        small_h = max(1, int(round(h * scale)))
        work_small = cv2.resize(img, (small_w, small_h), interpolation=cv2.INTER_AREA)
        sp_scaled = max(2.0, sp * scale)
    else:
        small_h, small_w = h, w
        work_small = img
        sp_scaled = sp

    # Build joint (y, x, color...) feature vectors on the working grid.
    ys, xs = np.mgrid[0:small_h, 0:small_w]
    color_flat = work_small.reshape(-1, 1 if is_gray else 3).astype(np.float32)
    spatial_flat = np.column_stack([ys.ravel(), xs.ravel()]).astype(np.float32)
    all_features = np.hstack([spatial_flat, color_flat])  # shape (N, 3 or 5)

    # Step 2: Shift a uniform grid of seed points toward density modes.
    stride = max(1, int(round(min(small_h, small_w) / 24)))
    seed_mask = np.zeros((small_h, small_w), dtype=bool)
    seed_mask[::stride, ::stride] = True
    seeds = all_features[seed_mask.ravel()].copy()

    sp_sq = sp_scaled ** 2
    sr_sq = sr ** 2
    sp_all = all_features[:, :2]
    col_all = all_features[:, 2:]

    for i in range(seeds.shape[0]):
        curr = seeds[i]
        for _ in range(max_iter):
            d_sp = np.sum((sp_all - curr[:2]) ** 2, axis=1)
            in_spatial = d_sp <= sp_sq
            if not np.any(in_spatial):
                break
            cand_col = col_all[in_spatial]
            d_col = np.sum((cand_col - curr[2:]) ** 2, axis=1)
            in_window = d_col <= sr_sq
            if not np.any(in_window):
                break
            nxt = all_features[in_spatial][in_window].mean(axis=0)
            if np.linalg.norm(nxt - curr) < 0.5:
                curr = nxt
                break
            curr = nxt
        seeds[i] = curr

    # Step 3: Merge converged seeds that lie within the same spatial & color basin.
    modes: list[np.ndarray] = []
    for s in seeds:
        merged = False
        for m in modes:
            if (
                np.sum((s[:2] - m[:2]) ** 2) <= sp_sq
                and np.sum((s[2:] - m[2:]) ** 2) <= (0.5 * sr) ** 2
            ):
                merged = True
                break
        if not merged:
            modes.append(s)
    mode_arr = np.vstack(modes).astype(np.float32)

    # Step 4: Assign every pixel on the working grid to its nearest mode
    # using normalized spatial + color distance.
    norm_scale = np.array(
        [1.0 / sp_scaled, 1.0 / sp_scaled] + [1.0 / sr] * (1 if is_gray else 3),
        dtype=np.float32,
    )
    feat_scaled = all_features * norm_scale
    mode_scaled = mode_arr * norm_scale
    dist_sq = (
        np.sum(feat_scaled ** 2, axis=1, keepdims=True)
        + np.sum(mode_scaled ** 2, axis=1)[None, :]
        - 2.0 * (feat_scaled @ mode_scaled.T)
    )
    small_labels = np.argmin(dist_sq, axis=1).reshape(small_h, small_w).astype(np.int32)

    # Step 5: Map labels back to the original image resolution if downscaled.
    label_map = (
        cv2.resize(small_labels, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        if scale < 1.0
        else small_labels
    )

    mode_colors = np.clip(np.round(mode_arr[:, 2:]), 0, 255).astype(np.uint8)
    if is_gray:
        segmented_image = mode_colors[:, 0][label_map]
    else:
        segmented_image = mode_colors[label_map]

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
