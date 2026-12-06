import numpy as np

MAX_COLORS = 500


def region_growing(image, seed_x, seed_y, threshold=15):
    # Return a region-growing mask from a seed coordinate and threshold
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    seed_value = image[seed_y, seed_x]
    to_visit = [(seed_y, seed_x)]
    mask[seed_y, seed_x] = 255

    while to_visit:
        row, col = to_visit.pop()
        for next_row, next_col in get_neighbors(row, col, mask.shape):
            if mask[next_row, next_col] == 0 and is_similar(
                image[next_row, next_col], seed_value, threshold
            ):
                mask[next_row, next_col] = 255
                to_visit.append((next_row, next_col))

    return mask


def get_neighbors(row, col, shape):
    # Return the up, down, left and right pixels that are inside the image
    neighbors = []
    for row_step, col_step in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        new_row = row + row_step
        new_col = col + col_step
        if 0 <= new_row < shape[0] and 0 <= new_col < shape[1]:
            neighbors.append((new_row, new_col))
    return neighbors


def is_similar(pixel, seed_value, threshold):
    # astype(int) avoids uint8 overflow when subtracting
    difference = np.abs(pixel.astype(int) - seed_value.astype(int))
    return difference.max() <= threshold



# =======================================================================
# =======================================================================



def agglomerative_segmentation(image, clusters=3):
    # Return a color or grayscale image segmented with agglomerative clustering
    centers, sizes = get_unique_colors(image)

    while len(centers) > clusters:
        centers, sizes = merge_closest(centers, sizes)

    return paint_image(image, centers)


def get_unique_colors(image):
    # Return each distinct color and how many pixels have it
    pixels = get_pixels(image)
    step = 1
    colors, counts = np.unique(pixels, axis=0, return_counts=True)

    # Too many colors would be too slow, so group similar ones together
    while len(colors) > MAX_COLORS:
        step *= 2
        colors, counts = np.unique(pixels // step * step, axis=0, return_counts=True)

    return colors, counts.astype(float)


def get_pixels(image):
    # Turn an image into a list of pixels (one row per pixel)
    height, width = image.shape[:2]
    return image.reshape(height * width, -1).astype(float)


def merge_closest(centers, sizes):
    # Merge the two closest clusters into one
    first, second = find_closest_pair(centers, sizes)
    total = sizes[first] + sizes[second]
    centers[first] = (
        centers[first] * sizes[first] + centers[second] * sizes[second]
    ) / total
    sizes[first] = total
    return np.delete(centers, second, axis=0), np.delete(sizes, second)


def find_closest_pair(centers, sizes):
    # Ward's cost: big clusters are harder to merge, which keeps segments balanced
    differences = centers[:, None, :] - centers[None, :, :]
    distances = (differences ** 2).sum(axis=2)
    pair_sizes = sizes[:, None] * sizes[None, :] / (sizes[:, None] + sizes[None, :])
    costs = distances * pair_sizes
    np.fill_diagonal(costs, np.inf)
    index = np.argmin(costs)
    return divmod(index, len(centers))


def paint_image(image, centers):
    # Give every pixel the color of its nearest cluster center
    pixels = get_pixels(image)
    differences = pixels[:, None, :] - centers[None, :, :]
    nearest = np.argmin((differences ** 2).sum(axis=2), axis=1)
    return centers[nearest].reshape(image.shape).astype(np.uint8)