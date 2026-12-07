"""Show an image next to its scikit-learn agglomerative segmentation."""
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.cluster import AgglomerativeClustering

IMAGE_PATH = "sphinx.png"
CLUSTERS = 3
SMALL_WIDTH = 80


def load_image(path):
    return Image.open(path).convert("RGB")


def shrink(image):
    # Agglomerative clustering is slow, so we cluster a small copy
    height = int(SMALL_WIDTH * image.height / image.width)
    return np.array(image.resize((SMALL_WIDTH, height)))


def segment(small):
    pixels = small.reshape(-1, 3)
    labels = AgglomerativeClustering(n_clusters=CLUSTERS).fit_predict(pixels)
    colors = np.array([pixels[labels == i].mean(axis=0) for i in range(CLUSTERS)])
    return colors[labels].reshape(small.shape).astype(np.uint8)


def show(original, result):
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(result, interpolation="nearest")
    plt.title(f"scikit-learn agglomerative ({CLUSTERS} clusters)")
    plt.axis("off")

    plt.show()


original = load_image(IMAGE_PATH)
result = segment(shrink(original))
show(original, result)