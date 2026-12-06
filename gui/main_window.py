"""Main application window."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QComboBox, QFileDialog, QGridLayout, QHBoxLayout,
                               QLabel, QMainWindow, QMessageBox, QPushButton,
                               QStatusBar, QVBoxLayout, QWidget)

from core.thresholding import histogram
from gui.features import run_feature
from gui.image_io import load_image, to_gray
from gui.sidebar import Sidebar
from gui.widgets import HistogramView, ImageViewer


class MainWindow(QMainWindow):
    """Workspace with four image panels and a project-specific sidebar."""
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Unsupervised Image Segmentation")
        self.resize(1350, 850)
        self._active_id = 0
        self._setup_ui()
        self._setup_actions()

    def _setup_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(8, 8, 8, 8)
        self.sidebar = Sidebar()
        self.sidebar.run_requested.connect(self._run_operation)
        layout.addWidget(self.sidebar)

        workspace = QWidget()
        workspace_layout = QVBoxLayout(workspace)
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel("Active panel:"))
        self.active_label = QLabel("1")
        toolbar.addWidget(self.active_label)
        open_button = QPushButton("Open Image")
        open_button.clicked.connect(self.open_image)
        toolbar.addWidget(open_button)
        clear_selected_button = QPushButton("Clear Selected")
        clear_selected_button.clicked.connect(self.clear_selected)
        toolbar.addWidget(clear_selected_button)
        clear_all_button = QPushButton("Clear All")
        clear_all_button.clicked.connect(self.clear_all)
        toolbar.addWidget(clear_all_button)
        toolbar.addSpacing(12)
        toolbar.addWidget(QLabel("Output window:"))
        self.output_window = QComboBox()
        for index in range(4):
            self.output_window.addItem(f"Window {index + 1}", index)
        self.output_window.setCurrentIndex(1)
        self.output_window.setToolTip("Choose the panel that receives the operation result.")
        self.output_window.currentIndexChanged.connect(self._refresh_output_histogram)
        toolbar.addWidget(self.output_window)
        toolbar.addStretch(1)
        toolbar.addWidget(QLabel("Select an input panel, an operation, and an output window."))
        workspace_layout.addLayout(toolbar)

        grid = QGridLayout()
        self.viewers = [
            ImageViewer(f"Window {index + 1} — Input / Output", index)
            for index in range(4)
        ]
        for index, viewer in enumerate(self.viewers):
            viewer.selected.connect(self._select_viewer)
            viewer.pixel_clicked.connect(self._pick_seed)
            grid.addWidget(viewer, index // 2, index % 2)
        workspace_layout.addLayout(grid, 1)
        histogram_row = QHBoxLayout()
        self.input_histogram = HistogramView("Input Histogram")
        self.output_histogram = HistogramView("Output Histogram")
        histogram_row.addWidget(self.input_histogram)
        histogram_row.addWidget(self.output_histogram)
        workspace_layout.addLayout(histogram_row)
        layout.addWidget(workspace, 1)
        self._select_viewer(0)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready — load an image to begin")

    def _setup_actions(self) -> None:
        open_action = QAction("Open Image…", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.open_image)
        exit_action = QAction("Exit", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(open_action)
        file_menu.addSeparator()
        file_menu.addAction(exit_action)

    def _select_viewer(self, viewer_id: int) -> None:
        self._active_id = viewer_id
        self.active_label.setText(str(viewer_id + 1))
        for viewer in self.viewers:
            viewer.set_active(viewer.viewer_id == viewer_id)
        self._show_input_histogram(self.viewers[viewer_id].image)

    def _pick_seed(self, viewer_id, x, y):
        # Clicks on the output window are ignored, only the original image sets the seed
        if viewer_id == self.output_window.currentData():
            return
        if not self.sidebar.set_seed(x, y):
            return
        for viewer in self.viewers:
            viewer.clear_marker()
        self.viewers[viewer_id].set_marker(x, y)
        self.statusBar().showMessage(f"Seed set to ({x}, {y})")

    def open_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open image", str(Path.home()), "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if not filename:
            return
        try:
            self.viewers[self._active_id].set_image(load_image(filename))
            self._show_input_histogram(self.viewers[self._active_id].image)
            self._refresh_output_histogram()
            self.statusBar().showMessage(f"Loaded {Path(filename).name}")
        except Exception as error:
            QMessageBox.critical(self, "Open failed", str(error))

    def clear_selected(self) -> None:
        """Clear only the currently selected input/output panel."""
        self.viewers[self._active_id].clear()
        self.input_histogram.set_histogram(None)
        self._refresh_output_histogram()
        self.statusBar().showMessage(f"Cleared Window {self._active_id + 1}")

    def clear_all(self) -> None:
        """Clear all four panels, leaving each available for new input or output."""
        for viewer in self.viewers:
            viewer.clear()
        self.input_histogram.set_histogram(None)
        self.output_histogram.set_histogram(None)
        self.statusBar().showMessage("Cleared all windows")

    def _run_operation(self, operation: str, params: dict) -> None:
        source = self.viewers[self._active_id].image
        if source is None:
            QMessageBox.information(self, "No image", "Load an image into the selected panel first.")
            return
        target = self.viewers[self.output_window.currentData()]
        try:
            result = run_feature(operation, source, params)
            if result is None:
                raise NotImplementedError(f"{operation} has not returned an image yet.")
            target.set_image(result)
            self.output_histogram.set_histogram(histogram(to_gray(result)))
            self._show_input_histogram(source)
            self.statusBar().showMessage(f"Completed: {operation} → Window {target.viewer_id + 1}")
        except NotImplementedError:
            QMessageBox.information(
                self, "Algorithm stub", f"{operation} is ready to be implemented in its corresponding core module."
            )
        except Exception as error:
            QMessageBox.critical(self, "Operation failed", str(error))

    def _show_input_histogram(self, image) -> None:
        """Render the supplied input using the team's histogram implementation."""
        values = None if image is None else histogram(to_gray(image))
        self.input_histogram.set_histogram(values)

    def _refresh_output_histogram(self) -> None:
        """Show the histogram of the panel currently selected as the output target."""
        image = self.viewers[self.output_window.currentData()].image
        self.output_histogram.set_histogram(None if image is None else histogram(to_gray(image)))