"""Reusable image viewer widgets."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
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
        self.canvas = QLabel("Open an image or send an output here")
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

    def clear(self) -> None:
        """Remove the image while keeping this panel available as input or output."""
        self._image = None
        self.canvas.setPixmap(None)
        self.canvas.setText("Open an image or send an output here")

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


class HistogramView(QFrame):
    """Lightweight 256-bin histogram plot rendered with Qt, not OpenCV."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self._histogram: np.ndarray | None = None
        self.setMinimumHeight(150)
        self.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 5)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-weight:600; color:#cdd6f4;")
        layout.addWidget(self.title)

    def set_histogram(self, values: np.ndarray | None) -> None:
        """Display the 256-bin array returned by the project's histogram function."""
        self._histogram = None if values is None else np.asarray(values).reshape(-1)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        plot = self.rect().adjusted(42, 32, -12, -24)
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setPen(QPen(QColor("#585b70"), 1))
        painter.drawLine(plot.bottomLeft(), plot.bottomRight())
        painter.drawLine(plot.bottomLeft(), plot.topLeft())

        if self._histogram is None or self._histogram.size == 0:
            painter.setPen(QColor("#6c7086"))
            painter.drawText(plot, Qt.AlignCenter, "No image selected")
            return

        values = self._histogram[:256]
        maximum = int(values.max())
        if maximum <= 0:
            return
        painter.setPen(QPen(QColor("#89b4fa"), 1))
        for index, count in enumerate(values):
            x = plot.left() + (index / 255) * plot.width()
            y = plot.bottom() - (int(count) / maximum) * plot.height()
            painter.drawLine(int(x), plot.bottom(), int(x), int(y))

        painter.setPen(QColor("#a6adc8"))
        painter.drawText(plot.left() - 30, plot.bottom() + 16, "0")
        painter.drawText(plot.right() - 14, plot.bottom() + 16, "255")

