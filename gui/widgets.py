"""Reusable image viewer widgets."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMenu,
                               QMessageBox, QSizePolicy, QVBoxLayout, QWidget)

from gui.image_io import save_image, to_pixmap

MIN_ZOOM = 1.0
MAX_ZOOM = 20.0
SAVE_FILTERS = {
    "PNG (*.png)": ".png",
    "JPEG (*.jpg *.jpeg)": ".jpg",
    "Bitmap (*.bmp)": ".bmp",
}


class ImageCanvas(QWidget):
    """Draws one image with zoom and pan.

    Every conversion between screen and image coordinates (clicks, the seed
    marker, the dotted outline) goes through _scale() and _top_left(), so they
    always agree with how the image is drawn.
    """
    pressed = Signal()
    pixel_clicked = Signal(int, int)
    double_clicked = Signal()
    menu_requested = Signal(QPoint)

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.pixmap = None
        self.image_width = 0
        self.image_height = 0
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.marker = None
        self.outline_mask = None
        self.edge_points = None
        self.phase = 0
        # When True a click is sent only after the double-click time has passed
        self.wait_for_double_click = True
        self._press_pos = None
        self._pan_start = (0.0, 0.0)
        self._dragging = False
        self._pending_click = None
        self._click_timer = QTimer(self)
        self._click_timer.setSingleShot(True)
        self._click_timer.timeout.connect(self._send_pending_click)
        self._phase_timer = QTimer(self)
        self._phase_timer.setInterval(100)
        self._phase_timer.timeout.connect(self._next_phase)

    # ---- content -------------------------------------------------------

    def set_image(self, image, keep_zoom=False):
        height, width = image.shape[:2]
        same_size = (width, height) == (self.image_width, self.image_height)
        self.pixmap = to_pixmap(image)
        self.image_width = width
        self.image_height = height
        self.marker = None
        if not (keep_zoom and same_size):
            self.zoom = 1.0
            self.pan_x = 0.0
            self.pan_y = 0.0
        self._view_changed()

    def clear(self):
        self.pixmap = None
        self.image_width = 0
        self.image_height = 0
        self.marker = None
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.set_outline_mask(None)

    def set_marker(self, x, y):
        self.marker = (x, y)
        self.update()

    def clear_marker(self):
        self.marker = None
        self.update()

    def set_outline_mask(self, mask):
        """Show an animated dotted border around a 0/255 mask (None removes it)."""
        self.outline_mask = mask
        self.edge_points = None
        if mask is None:
            self._phase_timer.stop()
        elif not self._phase_timer.isActive():
            self._phase_timer.start()
        self.update()

    def reset_zoom(self):
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._view_changed()

    # ---- the one transform ---------------------------------------------

    def _scale(self):
        fit = min(self.width() / self.image_width, self.height() / self.image_height)
        return fit * self.zoom

    def _top_left(self):
        scale = self._scale()
        left = (self.width() - self.image_width * scale) / 2 + self.pan_x
        top = (self.height() - self.image_height * scale) / 2 + self.pan_y
        return left, top

    def image_to_widget(self, x, y):
        scale = self._scale()
        left, top = self._top_left()
        return left + x * scale, top + y * scale

    def widget_to_image(self, x, y):
        scale = self._scale()
        left, top = self._top_left()
        return (x - left) / scale, (y - top) / scale

    def _view_changed(self):
        """Keep the image inside the view, then redraw."""
        if self.pixmap is not None:
            scale = self._scale()
            limit_x = max(0.0, (self.image_width * scale - self.width()) / 2)
            limit_y = max(0.0, (self.image_height * scale - self.height()) / 2)
            self.pan_x = max(-limit_x, min(limit_x, self.pan_x))
            self.pan_y = max(-limit_y, min(limit_y, self.pan_y))
        self.edge_points = None
        self.update()

    def _zoom_at(self, position, factor):
        new_zoom = max(MIN_ZOOM, min(MAX_ZOOM, self.zoom * factor))
        if new_zoom == self.zoom:
            return
        # Remember which image point is under the cursor, then keep it there
        image_x, image_y = self.widget_to_image(position.x(), position.y())
        self.zoom = new_zoom
        scale = self._scale()
        self.pan_x = position.x() - image_x * scale - (self.width() - self.image_width * scale) / 2
        self.pan_y = position.y() - image_y * scale - (self.height() - self.image_height * scale) / 2
        self._view_changed()

    # ---- mouse ---------------------------------------------------------

    def wheelEvent(self, event):  # noqa: N802
        if self.pixmap is None:
            return
        steps = event.angleDelta().y() / 120
        self._zoom_at(event.position(), 1.25 ** steps)
        event.accept()

    def mousePressEvent(self, event):  # noqa: N802
        if event.button() != Qt.LeftButton:
            return
        self.pressed.emit()
        self._press_pos = event.position()
        self._pan_start = (self.pan_x, self.pan_y)
        self._dragging = False

    def mouseMoveEvent(self, event):  # noqa: N802
        if self._press_pos is None or self.zoom <= MIN_ZOOM:
            return
        moved = event.position() - self._press_pos
        # Small movements are still a click, not a drag
        if not self._dragging and moved.manhattanLength() < 5:
            return
        self._dragging = True
        self.setCursor(Qt.ClosedHandCursor)
        self.pan_x = self._pan_start[0] + moved.x()
        self.pan_y = self._pan_start[1] + moved.y()
        self._view_changed()

    def mouseReleaseEvent(self, event):  # noqa: N802
        if event.button() != Qt.LeftButton or self._press_pos is None:
            return
        if not self._dragging:
            self._handle_click(event.position())
        self._press_pos = None
        self._dragging = False
        self.unsetCursor()

    def mouseDoubleClickEvent(self, event):  # noqa: N802
        # A double-click must not move the seed, so drop the click that started it
        self._click_timer.stop()
        self._pending_click = None
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit()

    def contextMenuEvent(self, event):  # noqa: N802
        self.menu_requested.emit(event.globalPos())

    def _handle_click(self, position):
        if self.pixmap is None:
            return
        image_x, image_y = self.widget_to_image(position.x(), position.y())
        x = math.floor(image_x)
        y = math.floor(image_y)
        if not (0 <= x < self.image_width and 0 <= y < self.image_height):
            return
        if self._click_timer.isActive():
            # A new click arrived before the previous one was sent
            self._click_timer.stop()
            self._send_pending_click()
        self._pending_click = (x, y)
        if self.wait_for_double_click:
            self._click_timer.start(QApplication.doubleClickInterval())
        else:
            self._send_pending_click()

    def _send_pending_click(self):
        if self._pending_click is None:
            return
        x, y = self._pending_click
        self._pending_click = None
        self.pixel_clicked.emit(x, y)

    # ---- painting ------------------------------------------------------

    def resizeEvent(self, event):  # noqa: N802
        self._view_changed()
        super().resizeEvent(event)

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#11111b"))
        if self.pixmap is None:
            painter.setPen(QColor("#6c7086"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Open an image or send an output here")
            return
        scale = self._scale()
        left, top = self._top_left()
        # Smooth when shrinking, sharp pixels when zoomed far in
        painter.setRenderHint(QPainter.SmoothPixmapTransform, scale < 3)
        painter.translate(left, top)
        painter.scale(scale, scale)
        painter.drawPixmap(0, 0, self.pixmap)
        painter.resetTransform()
        self._draw_marker(painter)
        self._draw_outline(painter)

    def _draw_marker(self, painter):
        if self.marker is None:
            return
        x, y = self.image_to_widget(self.marker[0] + 0.5, self.marker[1] + 0.5)
        painter.setPen(QPen(QColor("#f38ba8"), 2))
        painter.drawEllipse(QPointF(x, y), 5, 5)

    def _draw_outline(self, painter):
        if self.outline_mask is None:
            return
        if self.outline_mask.shape[:2] != (self.image_height, self.image_width):
            return
        if self.edge_points is None:
            self.edge_points = self._find_edge_points()
        rows, cols = self.edge_points
        if rows.size == 0:
            return
        # Black and white dashes, 4 px long, that slide as the phase changes
        white = ((rows + cols + self.phase) // 4) % 2
        overlay = np.zeros((self.height(), self.width(), 4), dtype=np.uint8)
        overlay[rows, cols, :3] = white[:, None] * 255
        overlay[rows, cols, 3] = 255
        image = QImage(overlay.data, self.width(), self.height(), self.width() * 4,
                       QImage.Format_RGBA8888)
        painter.drawImage(0, 0, image)

    def _find_edge_points(self):
        """Return the screen pixels (rows, cols) on the border of the mask."""
        # Look up the mask at every screen pixel, so the border is 1 px wide at any zoom
        scale = self._scale()
        left, top = self._top_left()
        cols = np.floor((np.arange(self.width()) + 0.5 - left) / scale).astype(int)
        rows = np.floor((np.arange(self.height()) + 0.5 - top) / scale).astype(int)
        col_ok = (cols >= 0) & (cols < self.image_width)
        row_ok = (rows >= 0) & (rows < self.image_height)
        rows = np.clip(rows, 0, self.image_height - 1)
        cols = np.clip(cols, 0, self.image_width - 1)
        inside = self.outline_mask[rows][:, cols] > 0
        inside[~row_ok, :] = False
        inside[:, ~col_ok] = False
        # Border = mask pixels with at least one 4-neighbour outside the mask
        padded = np.pad(inside, 1)
        surrounded = (padded[:-2, 1:-1] & padded[2:, 1:-1]
                      & padded[1:-1, :-2] & padded[1:-1, 2:])
        return np.nonzero(inside & ~surrounded)

    def _next_phase(self):
        self.phase = (self.phase + 1) % 8
        self.update()


class ImageViewer(QFrame):
    """A labelled, click-selectable panel that displays an image result."""
    selected = Signal(int)
    pixel_clicked = Signal(int, int, int)
    double_clicked = Signal(int)
    message = Signal(str)

    def __init__(self, title: str, viewer_id: int) -> None:
        super().__init__()
        self.viewer_id = viewer_id
        self._image: np.ndarray | None = None
        self._active = False
        self._has_mask_menu = False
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
        # The canvas draws the image and handles zoom, pan and clicks
        self.canvas = ImageCanvas()
        self.canvas.pressed.connect(lambda: self.selected.emit(self.viewer_id))
        self.canvas.pixel_clicked.connect(lambda x, y: self.pixel_clicked.emit(self.viewer_id, x, y))
        self.canvas.double_clicked.connect(lambda: self.double_clicked.emit(self.viewer_id))
        self.canvas.menu_requested.connect(self._show_menu)
        layout.addWidget(header)
        layout.addWidget(self.canvas, 1)
        self.set_active(False)

    @property
    def image(self) -> np.ndarray | None:
        return self._image

    def set_image(self, image: np.ndarray, keep_zoom=False) -> None:
        self._image = image.copy()
        self.canvas.set_image(self._image, keep_zoom)

    def clear(self) -> None:
        """Remove the image while keeping this panel available as input or output."""
        self._image = None
        self.canvas.clear()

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

    def set_marker(self, x, y):
        self.canvas.set_marker(x, y)

    def clear_marker(self):
        self.canvas.clear_marker()

    def set_outline(self, mask):
        self.canvas.set_outline_mask(mask)

    def set_wand_mode(self):
        """Use this viewer for the Magic Wand: instant clicks and a Save Mask menu entry."""
        self._has_mask_menu = True
        self.canvas.wait_for_double_click = False

    def _show_menu(self, global_pos):
        menu = QMenu(self)
        save_action = menu.addAction("Save Image...")
        save_action.setEnabled(self._image is not None)
        save_action.triggered.connect(self._save_image)
        if self._has_mask_menu:
            mask_action = menu.addAction("Save Mask...")
            mask_action.setEnabled(self.canvas.outline_mask is not None)
            mask_action.triggered.connect(self._save_mask)
        menu.addSeparator()
        reset_action = menu.addAction("Reset Zoom")
        reset_action.triggered.connect(self.canvas.reset_zoom)
        menu.exec(global_pos)

    def _save_image(self):
        self._save_to_file(self._image, "Save Image", "image.png")

    def _save_mask(self):
        self._save_to_file(self.canvas.outline_mask, "Save Mask", "mask.png")

    def _save_to_file(self, image, title, default_name):
        path, chosen_filter = QFileDialog.getSaveFileName(
            self, title, str(Path.home() / default_name), ";;".join(SAVE_FILTERS)
        )
        if not path:
            return
        if Path(path).suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
            path += SAVE_FILTERS.get(chosen_filter, ".png")
        try:
            save_image(path, image)
            self.message.emit(f"Saved {Path(path).name}")
        except Exception as error:
            QMessageBox.critical(self, "Save failed", str(error))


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