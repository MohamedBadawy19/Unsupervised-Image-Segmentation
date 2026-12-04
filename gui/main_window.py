"""Main application window."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QPushButton, QStatusBar,
                               QVBoxLayout, QWidget)

from gui.features import run_feature
from gui.image_io import load_image
from gui.sidebar import Sidebar
from gui.widgets import ImageViewer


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
        clear_button = QPushButton("Clear Results")
        clear_button.clicked.connect(self.clear_results)
        toolbar.addWidget(clear_button)
        toolbar.addStretch(1)
        toolbar.addWidget(QLabel("Select an image panel, then choose an operation."))
        workspace_layout.addLayout(toolbar)

        grid = QGridLayout()
        self.viewers = [ImageViewer("Input" if i == 0 else f"Output {i}", i) for i in range(4)]
        for index, viewer in enumerate(self.viewers):
            viewer.selected.connect(self._select_viewer)
            grid.addWidget(viewer, index // 2, index % 2)
        workspace_layout.addLayout(grid, 1)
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

    def open_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open image", str(Path.home()), "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if not filename:
            return
        try:
            self.viewers[self._active_id].set_image(load_image(filename))
            self.statusBar().showMessage(f"Loaded {Path(filename).name}")
        except Exception as error:
            QMessageBox.critical(self, "Open failed", str(error))

    def clear_results(self) -> None:
        for viewer in self.viewers[1:]:
            viewer.canvas.setText("Output will appear here")
            viewer.canvas.setPixmap(None)
            viewer._image = None

    def _run_operation(self, operation: str, params: dict) -> None:
        source = self.viewers[self._active_id].image
        if source is None:
            QMessageBox.information(self, "No image", "Load an image into the selected panel first.")
            return
        target = self.viewers[(self._active_id + 1) % len(self.viewers)]
        try:
            result = run_feature(operation, source, params)
            if result is None:
                raise NotImplementedError(f"{operation} has not returned an image yet.")
            target.set_image(result)
            self._select_viewer(target.viewer_id)
            self.statusBar().showMessage(f"Completed: {operation}")
        except NotImplementedError:
            QMessageBox.information(
                self, "Algorithm stub", f"{operation} is ready to be implemented in core/segmentation.py."
            )
        except Exception as error:
            QMessageBox.critical(self, "Operation failed", str(error))

