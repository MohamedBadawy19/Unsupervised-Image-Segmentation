"""Image loading, conversion, and Qt pixmap helpers."""
from __future__ import annotations

import os

import cv2
import numpy as np
from PySide6.QtGui import QImage, QPixmap


def load_image(path: str) -> np.ndarray:
    """Load an image as RGB uint8."""
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not load image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_image(path, image):
    """Save an RGB or grayscale array to disk (the reverse of load_image)."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    extension = os.path.splitext(path)[1]
    done, encoded = cv2.imencode(extension, image)
    if not done:
        raise ValueError(f"Could not save image: {path}")
    # Writing the bytes ourselves also works for paths with non-English letters
    with open(path, "wb") as file:
        file.write(encoded.tobytes())


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert RGB image to grayscale without changing grayscale inputs."""
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def to_pixmap(image: np.ndarray) -> QPixmap:
    """Convert a grayscale or RGB array to a safe QPixmap copy."""
    image = np.ascontiguousarray(image)
    if image.ndim == 2:
        height, width = image.shape
        qimage = QImage(image.data, width, height, width, QImage.Format_Grayscale8)
    else:
        height, width, _ = image.shape
        qimage = QImage(image.data, width, height, width * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())