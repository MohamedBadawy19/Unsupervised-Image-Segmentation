"""Main application window."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QMainWindow, QMessageBox, QPushButton,
                               QStatusBar, QVBoxLayout, QWidget)

from core.thresholding import histogram
from gui.features import run_feature
from gui.image_io import load_image, to_gray
from gui.sidebar import Sidebar
from gui.widgets import HistogramView, ImageViewer

# Id of the large Magic Wand viewer (the four normal windows are 0 to 3)
WAND_VIEWER_ID = 4


@dataclass
class WorkspaceSnapshot:
    """Restorable state for a user-visible workspace action."""

    images: list[np.ndarray | None]
    active_id: int
    output_id: int


class MainWindow(QMainWindow):
    """Workspace with four image panels and a project-specific sidebar."""
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Unsupervised Image Segmentation")
        self.resize(1350, 850)
        self._active_id = 0
        self._undo_stack: list[WorkspaceSnapshot] = []
        self._focus_id = None
        self._wand_on = False
        self._seed_picked = False
        self._live_undo_key = None
        # Waits until changes stop (e.g. a slider drag) so the live run happens once
        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(300)
        self._live_timer.timeout.connect(self._run_live)
        self._setup_ui()
        self._setup_actions()

    def _setup_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(8, 8, 8, 8)
        self.sidebar = Sidebar()
        self.sidebar.run_requested.connect(self._run_operation)
        self.sidebar.settings_changed.connect(self._schedule_live_run)
        self.sidebar.settings_changed.connect(self._hide_seed_marker)
        self.sidebar.wand_toggled.connect(self._on_wand_toggled)
        layout.addWidget(self.sidebar)

        workspace = QWidget()
        workspace_layout = QVBoxLayout(workspace)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(8)
        workspace_header = QFrame()
        workspace_header.setObjectName("workspaceHeader")
        header_layout = QHBoxLayout(workspace_header)
        header_layout.setContentsMargins(12, 8, 12, 8)
        header_title = QLabel("SEGMENTATION WORKSPACE")
        header_title.setObjectName("workspaceTitle")
        header_subtitle = QLabel("Four reusable input / output windows")
        header_subtitle.setObjectName("workspaceSubtitle")
        header_layout.addWidget(header_title)
        header_layout.addWidget(header_subtitle)
        header_layout.addStretch(1)
        workspace_layout.addWidget(workspace_header)
        toolbar_frame = QFrame()
        toolbar_frame.setObjectName("workspaceToolbar")
        toolbar = QHBoxLayout(toolbar_frame)
        toolbar.setContentsMargins(10, 6, 10, 6)
        toolbar.setSpacing(7)
        toolbar.addWidget(QLabel("Active panel:"))
        self.active_label = QLabel("1")
        toolbar.addWidget(self.active_label)
        open_button = QPushButton("Open Image")
        open_button.clicked.connect(self.open_image)
        toolbar.addWidget(open_button)
        clear_selected_button = QPushButton("Clear")
        clear_selected_button.clicked.connect(self.clear_selected)
        clear_selected_button.setToolTip("Clear the active window")
        toolbar.addWidget(clear_selected_button)
        clear_all_button = QPushButton("Clear All")
        clear_all_button.clicked.connect(self.clear_all)
        toolbar.addWidget(clear_all_button)
        self.undo_button = QPushButton("Undo")
        self.undo_button.clicked.connect(self.undo)
        toolbar.addWidget(self.undo_button)
        toolbar.addSpacing(12)
        toolbar.addWidget(QLabel("Output:"))
        self.output_window = QComboBox()
        for index in range(4):
            self.output_window.addItem(f"Window {index + 1}", index)
        self.output_window.setCurrentIndex(1)
        self.output_window.setToolTip("Choose the panel that receives the operation result.")
        self.output_window.currentIndexChanged.connect(self._on_output_window_changed)
        toolbar.addWidget(self.output_window)
        use_output_button = QPushButton("Use as Input")
        use_output_button.clicked.connect(self.use_output_as_input)
        use_output_button.setToolTip("Select the chosen output window as the next input panel.")
        toolbar.addWidget(use_output_button)
        swap_button = QPushButton("Swap")
        swap_button.clicked.connect(self.swap_with_output)
        swap_button.setToolTip("Swap the active panel with the chosen output window.")
        toolbar.addWidget(swap_button)
        toolbar.addStretch(1)
        hint = QLabel("Select input → choose output → apply")
        hint.setObjectName("workspaceHint")
        toolbar.addWidget(hint)
        workspace_layout.addWidget(toolbar_frame)

        grid = QGridLayout()
        self.viewers = [
            ImageViewer(f"Window {index + 1} — Input / Output", index)
            for index in range(4)
        ]
        for index, viewer in enumerate(self.viewers):
            viewer.selected.connect(self._on_viewer_selected)
            viewer.pixel_clicked.connect(self._pick_seed)
            viewer.double_clicked.connect(self._toggle_focus)
            viewer.message.connect(self._show_status)
            grid.addWidget(viewer, index // 2, index % 2)
        # The Magic Wand viewer covers the whole grid area while it is visible
        self.wand_viewer = ImageViewer("Magic Wand — click the image to select a region", WAND_VIEWER_ID)
        self.wand_viewer.set_wand_mode()
        self.wand_viewer.set_active(True)
        self.wand_viewer.pixel_clicked.connect(self._pick_seed)
        self.wand_viewer.message.connect(self._show_status)
        self.wand_viewer.hide()
        grid.addWidget(self.wand_viewer, 0, 0, 2, 2)
        workspace_layout.addLayout(grid, 1)
        histogram_row = QHBoxLayout()
        self.input_histogram = HistogramView("Input Histogram")
        self.output_histogram = HistogramView("Output Histogram")
        histogram_row.addWidget(self.input_histogram)
        histogram_row.addWidget(self.output_histogram)
        workspace_layout.addLayout(histogram_row)
        layout.addWidget(workspace, 1)
        self._select_viewer(0)
        self._update_undo_state()
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready — load an image to begin")

    def _setup_actions(self) -> None:
        open_action = QAction("Open Image…", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.open_image)
        undo_action = QAction("Undo", self)
        undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        undo_action.triggered.connect(self.undo)
        exit_action = QAction("Exit", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(open_action)
        file_menu.addAction(undo_action)
        file_menu.addSeparator()
        file_menu.addAction(exit_action)
        escape_shortcut = QShortcut(QKeySequence(Qt.Key_Escape), self)
        escape_shortcut.activated.connect(self._leave_focus)

    def _select_viewer(self, viewer_id: int) -> None:
        self._active_id = viewer_id
        self.active_label.setText(str(viewer_id + 1))
        for viewer in self.viewers:
            viewer.set_active(viewer.viewer_id == viewer_id)
        self._show_input_histogram(self.viewers[viewer_id].image)
        self._update_role_badges()
        self._refresh_wand_view()

    def _on_viewer_selected(self, viewer_id):
        """The user clicked a window: make it the input and update the live result."""
        changed = viewer_id != self._active_id
        self._select_viewer(viewer_id)
        if changed:
            self._schedule_live_run()

    def _show_status(self, text):
        self.statusBar().showMessage(text)

    def _hide_seed_marker(self):
        # The red seed marker only makes sense for Region Growing
        if self.sidebar.operation.currentText() != "Region Growing":
            for viewer in self.viewers:
                viewer.clear_marker()

    def _pick_seed(self, viewer_id, x, y):
        # Any populated window can be reused as an input, including a prior output.
        if not self.sidebar.set_seed(x, y):
            return
        self._seed_picked = True
        for viewer in self.viewers:
            viewer.clear_marker()
        if viewer_id == WAND_VIEWER_ID:
            # The Magic Wand shows the active input window, so mark the seed there
            viewer_id = self._active_id
        self.viewers[viewer_id].set_marker(x, y)
        self.statusBar().showMessage(f"Seed set to ({x}, {y})")
        if self._wand_on:
            # Clicking in the Magic Wand selects right away, without waiting for the timer
            self._live_timer.stop()
            self._update_wand_mask()

    def open_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open image", str(Path.home()), "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if not filename:
            return
        try:
            image = load_image(filename)
            self._record_undo()
            self.viewers[self._active_id].set_image(image)
            self._seed_picked = False
            self._show_input_histogram(self.viewers[self._active_id].image)
            self._refresh_output_histogram()
            self._refresh_wand_view()
            self.statusBar().showMessage(f"Loaded {Path(filename).name}")
        except Exception as error:
            QMessageBox.critical(self, "Open failed", str(error))

    def clear_selected(self) -> None:
        """Clear only the currently selected input/output panel."""
        if self.viewers[self._active_id].image is None:
            self.statusBar().showMessage(f"Window {self._active_id + 1} is already empty")
            return
        self._record_undo()
        self.viewers[self._active_id].clear()
        self.input_histogram.set_histogram(None)
        self._refresh_output_histogram()
        self._refresh_wand_view()
        self.statusBar().showMessage(f"Cleared Window {self._active_id + 1}")

    def clear_all(self) -> None:
        """Clear all four panels, leaving each available for new input or output."""
        if not any(viewer.image is not None for viewer in self.viewers):
            self.statusBar().showMessage("All windows are already empty")
            return
        self._record_undo()
        for viewer in self.viewers:
            viewer.clear()
        self.input_histogram.set_histogram(None)
        self.output_histogram.set_histogram(None)
        self._refresh_wand_view()
        self.statusBar().showMessage("Cleared all windows")

    def use_output_as_input(self) -> None:
        """Make the selected output window the active input without copying data."""
        output_id = self.output_window.currentData()
        if self.viewers[output_id].image is None:
            QMessageBox.information(self, "No output image", "The selected output window is empty.")
            return
        self._select_viewer(output_id)
        self.statusBar().showMessage(f"Window {output_id + 1} is now the active input")

    def swap_with_output(self) -> None:
        """Swap the active panel and output target so results can be compared easily."""
        output_id = self.output_window.currentData()
        if output_id == self._active_id:
            QMessageBox.information(self, "Choose another window", "Select a different output window to swap.")
            return
        self._record_undo()
        source_image = self.viewers[self._active_id].image
        output_image = self.viewers[output_id].image
        if output_image is None:
            self.viewers[self._active_id].clear()
        else:
            self.viewers[self._active_id].set_image(output_image)
        if source_image is None:
            self.viewers[output_id].clear()
        else:
            self.viewers[output_id].set_image(source_image)
        self._select_viewer(self._active_id)
        self._refresh_output_histogram()
        self.statusBar().showMessage(
            f"Swapped Window {self._active_id + 1} and Window {output_id + 1}"
        )

    def undo(self) -> None:
        """Restore the workspace state before the most recent user action."""
        if not self._undo_stack:
            self.statusBar().showMessage("Nothing to undo")
            return
        snapshot = self._undo_stack.pop()
        self._live_undo_key = None
        for viewer, image in zip(self.viewers, snapshot.images):
            if image is None:
                viewer.clear()
            else:
                viewer.set_image(image)
        self.output_window.setCurrentIndex(snapshot.output_id)
        self._select_viewer(snapshot.active_id)
        self._refresh_output_histogram()
        self._update_undo_state()
        self.statusBar().showMessage("Undid the previous action")

    def _run_operation(self, operation: str, params: dict) -> None:
        self._live_timer.stop()
        if self._wand_on:
            self._update_wand_mask()
            return
        source = self.viewers[self._active_id].image
        if source is None:
            QMessageBox.information(self, "No image", "Load an image into the selected panel first.")
            return
        target = self.viewers[self.output_window.currentData()]
        try:
            result = run_feature(operation, source, params)
            if result is None:
                raise NotImplementedError(f"{operation} has not returned an image yet.")
            self._record_undo()
            target.set_image(result, keep_zoom=True)
            self.output_histogram.set_histogram(histogram(to_gray(result)))
            self._show_input_histogram(source)
            self.statusBar().showMessage(f"Completed: {operation} → Window {target.viewer_id + 1}")
        except NotImplementedError:
            QMessageBox.information(
                self, "Algorithm stub", f"{operation} is ready to be implemented in its corresponding core module."
            )
        except Exception as error:
            QMessageBox.critical(self, "Operation failed", str(error))

    def _schedule_live_run(self):
        if self.sidebar.live_enabled():
            self._live_timer.start()

    def _run_live(self):
        """Re-run the current operation quietly: problems go to the status bar, never a popup."""
        if not self.sidebar.live_enabled():
            return
        if self._wand_on:
            self._update_wand_mask()
            return
        source = self.viewers[self._active_id].image
        if source is None:
            self.statusBar().showMessage("Live update: load an image into the active window first")
            return
        output_id = self.output_window.currentData()
        if output_id == self._active_id:
            self.statusBar().showMessage("Live update paused: choose an output window different from the input")
            return
        operation = self.sidebar.operation.currentText()
        try:
            result = run_feature(operation, source, self.sidebar.parameters())
            if result is None:
                raise NotImplementedError
            # One undo entry for a whole series of live runs of the same operation
            key = (self._active_id, output_id, operation)
            if key != self._live_undo_key:
                self._record_undo()
                self._live_undo_key = key
            self.viewers[output_id].set_image(result, keep_zoom=True)
            self.output_histogram.set_histogram(histogram(to_gray(result)))
            self._show_input_histogram(source)
            self.statusBar().showMessage(f"Live: {operation} → Window {output_id + 1}")
        except NotImplementedError:
            self.statusBar().showMessage(f"Live update: {operation} is not implemented yet")
        except Exception as error:
            self.statusBar().showMessage(f"Live update failed: {error}")

    def _toggle_focus(self, viewer_id):
        """Double-click: show only this window full size, or go back to the grid."""
        if self._focus_id is None:
            self._focus_id = viewer_id
            self._select_viewer(viewer_id)
            self.statusBar().showMessage(
                f"Window {viewer_id + 1} full size — double-click or press Esc to go back"
            )
        else:
            self._focus_id = None
        self._apply_view_mode()

    def _leave_focus(self):
        if self._focus_id is not None and not self._wand_on:
            self._focus_id = None
            self._apply_view_mode()

    def _apply_view_mode(self):
        """Show the grid, a single focused window, or the Magic Wand window."""
        for viewer in self.viewers:
            in_focus = self._focus_id is None or viewer.viewer_id == self._focus_id
            viewer.setVisible(in_focus and not self._wand_on)
        self.wand_viewer.setVisible(self._wand_on)

    def _on_wand_toggled(self, checked):
        self._wand_on = checked
        self._apply_view_mode()
        if checked:
            self._refresh_wand_view()
            self.statusBar().showMessage("Magic Wand View — click the image to select a region")
        else:
            self.wand_viewer.clear()
            self._schedule_live_run()

    def _refresh_wand_view(self):
        """Show the active input image in the Magic Wand window and redo the selection."""
        if not self._wand_on:
            return
        image = self.viewers[self._active_id].image
        if image is None:
            self.wand_viewer.clear()
            return
        self.wand_viewer.set_image(image, keep_zoom=True)
        self._update_wand_mask()

    def _update_wand_mask(self):
        if not self._seed_picked:
            self.wand_viewer.set_outline(None)
            self.statusBar().showMessage("Magic Wand: click the image to select a region")
            return
        source = self.viewers[self._active_id].image
        if source is None:
            self.wand_viewer.set_outline(None)
            self.statusBar().showMessage("Magic Wand: load an image into the active window first")
            return
        try:
            mask = run_feature("Region Growing", source, self.sidebar.parameters())
        except Exception as error:
            self.wand_viewer.set_outline(None)
            self.statusBar().showMessage(f"Magic Wand failed: {error}")
            return
        self.wand_viewer.set_outline(mask)
        self.statusBar().showMessage(f"Magic Wand: {int((mask > 0).sum())} pixels selected")

    def _show_input_histogram(self, image) -> None:
        """Render the supplied input using the team's histogram implementation."""
        values = None if image is None else histogram(to_gray(image))
        self.input_histogram.set_histogram(values)

    def _refresh_output_histogram(self) -> None:
        """Show the histogram of the panel currently selected as the output target."""
        image = self.viewers[self.output_window.currentData()].image
        self.output_histogram.set_histogram(None if image is None else histogram(to_gray(image)))

    def _on_output_window_changed(self) -> None:
        self._refresh_output_histogram()
        self._update_role_badges()

    def _update_role_badges(self) -> None:
        """Mark the reusable windows currently routed as input and output."""
        output_id = self.output_window.currentData()
        for viewer in self.viewers:
            is_input = viewer.viewer_id == self._active_id
            is_output = viewer.viewer_id == output_id
            role = "BOTH" if is_input and is_output else "INPUT" if is_input else "OUTPUT" if is_output else ""
            viewer.set_role(role)

    def _record_undo(self) -> None:
        """Save the current four-window workspace before a mutating action."""
        self._live_undo_key = None
        images = [None if viewer.image is None else viewer.image.copy() for viewer in self.viewers]
        self._undo_stack.append(
            WorkspaceSnapshot(images, self._active_id, self.output_window.currentData())
        )
        # Workspace images can be sizeable; keep undo history bounded.
        if len(self._undo_stack) > 20:
            self._undo_stack.pop(0)
        self._update_undo_state()

    def _update_undo_state(self) -> None:
        self.undo_button.setEnabled(bool(self._undo_stack))