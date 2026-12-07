"""Reusable image viewer widgets."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from gui.image_io import to_pixmap


class ImageViewer(QFrame):
    """A labelled, click-selectable panel that displays an image result."""
    selected = Signal(int)
    pixel_clicked = Signal(int, int, int)

    def __init__(self, title: str, viewer_id: int) -> None:
        super().__init__()
        self.viewer_id = viewer_id
        self._image: np.ndarray | None = None
        self._active = False
        self._marker = None
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumSize(230, 180)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(2, 0, 2, 0)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-weight:600; color:#cdd6f4; padding:3px;")
        self.badge = QLabel()
        self.badge.setVisible(False)
        header_layout.addWidget(self.title)
        header_layout.addStretch(1)
        header_layout.addWidget(self.badge)
        self.canvas = QLabel("Open an image or send an output here")
        self.canvas.setAlignment(Qt.AlignCenter)
        self.canvas.setStyleSheet("color:#6c7086; background:#11111b;")
        # QLabel receives clicks itself, so the parent frame's mouse handler
        # does not see clicks made directly on the image area.
        self.canvas.installEventFilter(self)
        layout.addWidget(header)
        layout.addWidget(self.canvas, 1)
        self.set_active(False)

    @property
    def image(self) -> np.ndarray | None:
        return self._image

    def set_image(self, image: np.ndarray) -> None:
        self._image = image.copy()
        self._marker = None
        self._render()

    def clear(self) -> None:
        """Remove the image while keeping this panel available as input or output."""
        self._image = None
        self._marker = None
        self.canvas.clear()
        self.canvas.setText("Open an image or send an output here")

    def set_active(self, active: bool) -> None:
        self._active = active
        color = "#89b4fa" if active else "#313244"
        self.setStyleSheet(f"ImageViewer {{ border: 2px solid {color}; border-radius:6px; background:#1e1e2e; }}")

    def set_role(self, role: str) -> None:
        """Show a small routing badge matching Task 2's window affordances."""
        if not role:
            self.badge.hide()
            return
        colors = {
            "INPUT": ("#a6e3a1", "#1e1e2e"),
            "OUTPUT": ("#89b4fa", "#11111b"),
            "BOTH": ("#f9e2af", "#1e1e2e"),
        }
        background, foreground = colors[role]
        self.badge.setText(role)
        self.badge.setStyleSheet(
            f"font-size:9px;font-weight:bold;padding:2px 6px;border-radius:3px;"
            f"background:{background};color:{foreground};"
        )
        self.badge.show()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.selected.emit(self.viewer_id)
        super().mousePressEvent(event)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if watched is self.canvas and event.type() == QEvent.MouseButtonPress:
            self.selected.emit(self.viewer_id)
            self._send_clicked_pixel(event.position())
        return super().eventFilter(watched, event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        self._render()
        super().resizeEvent(event)

    def _render(self) -> None:
        if self._image is None:
            return
        pixmap = to_pixmap(self._image)
        pixmap = pixmap.scaled(self.canvas.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._draw_marker(pixmap)
        self.canvas.setPixmap(pixmap)

    def _send_clicked_pixel(self, position):
        # The image is scaled and centered in the label, so convert the click to a real pixel
        pixmap = self.canvas.pixmap()
        if self._image is None or pixmap is None or pixmap.isNull():
            return
        left = (self.canvas.width() - pixmap.width()) / 2
        top = (self.canvas.height() - pixmap.height()) / 2
        x = int((position.x() - left) * self._image.shape[1] / pixmap.width())
        y = int((position.y() - top) * self._image.shape[0] / pixmap.height())
        if 0 <= x < self._image.shape[1] and 0 <= y < self._image.shape[0]:
            self.pixel_clicked.emit(self.viewer_id, x, y)

    def set_marker(self, x, y):
        self._marker = (x, y)
        self._render()

    def clear_marker(self):
        self._marker = None
        self._render()

    def _draw_marker(self, pixmap):
        if self._marker is None:
            return
        x = self._marker[0] * pixmap.width() / self._image.shape[1]
        y = self._marker[1] * pixmap.height() / self._image.shape[0]
        painter = QPainter(pixmap)
        painter.setPen(QPen(QColor("#f38ba8"), 2))
        painter.drawEllipse(QPointF(x, y), 5, 5)
        painter.end()

class _HistogramPlot(QWidget):
    """Paint the histogram in its own child widget, below the title."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.values: np.ndarray | None = None
        self.setMinimumHeight(100)
        self.setStyleSheet("background: transparent;")

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        plot = self.rect().adjusted(38, 8, -8, -22)
        if plot.width() <= 0 or plot.height() <= 0:
            return

        painter.setPen(QPen(QColor("#585b70"), 1))
        painter.drawLine(plot.bottomLeft(), plot.bottomRight())
        painter.drawLine(plot.bottomLeft(), plot.topLeft())

        if self.values is None or self.values.size == 0:
            painter.setPen(QColor("#6c7086"))
            painter.drawText(plot, Qt.AlignCenter, "No image selected")
            return

        values = self.values[:256]
        maximum = int(values.max())
        if maximum <= 0:
            return

        # Fill one narrow bar per intensity. The previous frame-level drawing
        # was obscured by the stylesheet/layout on some Qt platforms.
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#89b4fa"))
        for index, count in enumerate(values):
            if count <= 0:
                continue
            x0 = plot.left() + round(index * plot.width() / 256)
            x1 = plot.left() + round((index + 1) * plot.width() / 256)
            height = max(1, round(int(count) * plot.height() / maximum))
            painter.drawRect(x0, plot.bottom() - height, max(1, x1 - x0), height)

        painter.setPen(QColor("#a6adc8"))
        painter.drawText(2, plot.top() + 5, "Count")
        painter.drawText(plot.left() - 4, self.height() - 3, "0")
        painter.drawText(plot.right() - 18, self.height() - 3, "255")


class HistogramView(QFrame):
    """Lightweight 256-bin histogram plot rendered with Qt, not OpenCV."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self.setMinimumHeight(150)
        self.setFrameShape(QFrame.StyledPanel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 5)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-weight:600; color:#cdd6f4;")
        layout.addWidget(self.title)
        self.plot = _HistogramPlot(self)
        layout.addWidget(self.plot, 1)

    def set_histogram(self, values: np.ndarray | None) -> None:
        """Display the 256-bin array returned by the project's histogram function."""
        self.plot.values = None if values is None else np.asarray(values).reshape(-1)
        self.plot.update()

