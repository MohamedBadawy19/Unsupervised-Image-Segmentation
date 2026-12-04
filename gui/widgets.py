"""Reusable image viewer widgets."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from gui.image_io import to_pixmap


class ImageViewer(QFrame):
    """A labelled, click-selectable panel that displays an image result."""
    selected = Signal(int)

    def __init__(self, title: str, viewer_id: int) -> None:
        super().__init__()
        self.viewer_id = viewer_id
        self._image: np.ndarray | None = None
        self._active = False
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumSize(230, 180)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-weight:600; color:#cdd6f4; padding:3px;")
        self.canvas = QLabel("Open an image")
        self.canvas.setAlignment(Qt.AlignCenter)
        self.canvas.setStyleSheet("color:#6c7086; background:#11111b;")
        layout.addWidget(self.title)
        layout.addWidget(self.canvas, 1)
        self.set_active(False)

    @property
    def image(self) -> np.ndarray | None:
        return self._image

    def set_image(self, image: np.ndarray) -> None:
        self._image = image.copy()
        self._render()

    def set_active(self, active: bool) -> None:
        self._active = active
        color = "#89b4fa" if active else "#313244"
        self.setStyleSheet(f"ImageViewer {{ border: 2px solid {color}; border-radius:6px; background:#1e1e2e; }}")

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.selected.emit(self.viewer_id)
        super().mousePressEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        self._render()
        super().resizeEvent(event)

    def _render(self) -> None:
        if self._image is None:
            return
        pixmap = to_pixmap(self._image)
        self.canvas.setPixmap(pixmap.scaled(self.canvas.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

