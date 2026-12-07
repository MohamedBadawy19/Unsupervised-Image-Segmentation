"""Polished, sectioned operation sidebar for the segmentation workspace."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGroupBox,
    QHBoxLayout, QLabel, QPushButton, QRadioButton, QScrollArea, QSlider,
    QSpinBox, QVBoxLayout, QWidget,
)


OPERATIONS = {
    "Thresholding": ["Optimal Threshold", "Otsu", "Spectral Threshold", "Local Threshold"],
    "Segmentation": ["K-Means", "Region Growing", "Agglomerative", "Mean Shift"],
}


class ParameterSlider(QWidget):
    """A compact slider/spinbox-style control for integer parameters."""

    def __init__(self, name: str, default: int, low: int, high: int) -> None:
        super().__init__()
        self.setObjectName(name)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(low, high)
        self.slider.setValue(default)
        self.value_label = QLabel(str(default))
        self.value_label.setFixedWidth(34)
        self.value_label.setAlignment(Qt.AlignCenter)
        self.value_label.setStyleSheet(
            "background:#313244;border-radius:4px;padding:3px;color:#cdd6f4;"
        )
        self.slider.valueChanged.connect(lambda value: self.value_label.setText(str(value)))
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.value_label)

    def value(self) -> int:
        return self.slider.value()


class Sidebar(QScrollArea):
    """Task-2-style sidebar that emits operation requests and owns no images."""

    run_requested = Signal(str, dict)
    settings_changed = Signal()
    wand_toggled = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setMinimumWidth(310)
        self.setMaximumWidth(310)
        self.setFrameShape(QFrame.NoFrame)

        body = QWidget()
        body.setObjectName("sidebarBody")
        self.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(9)

        title = QLabel("IMAGE SEGMENTATION")
        title.setObjectName("sidebarTitle")
        subtitle = QLabel("Choose an operation and tune its parameters")
        subtitle.setObjectName("sidebarSubtitle")
        layout.addWidget(title)
        layout.addWidget(subtitle)

        parameters_section = self._build_parameters_section()
        # Built before the operation section, which needs the Magic Wand checkbox
        run_section = self._build_run_section()
        layout.addWidget(self._build_operation_section())
        layout.addWidget(parameters_section)
        layout.addWidget(run_section)
        layout.addStretch(1)


    def _section(self, title: str) -> QGroupBox:
        box = QGroupBox(title)
        box.setObjectName("sidebarSection")
        return box

    def _build_operation_section(self) -> QGroupBox:
        box = self._section("Operation")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(10, 20, 10, 10)
        layout.setSpacing(7)

        category_label = QLabel("CATEGORY")
        category_label.setObjectName("fieldLabel")
        self.category = QComboBox()
        self.category.addItems(OPERATIONS)
        layout.addWidget(category_label)
        layout.addWidget(self.category)

        operation_label = QLabel("METHOD")
        operation_label.setObjectName("fieldLabel")
        self.operation = QComboBox()
        layout.addWidget(operation_label)
        layout.addWidget(self.operation)

        self.category.currentTextChanged.connect(self._populate_operations)
        self.operation.currentTextChanged.connect(self._populate_parameters)
        self._populate_operations(self.category.currentText())
        return box

    def _build_parameters_section(self) -> QGroupBox:
        self.params_box = self._section("Parameters")
        self.form = QFormLayout(self.params_box)
        self.form.setContentsMargins(10, 22, 10, 10)
        self.form.setSpacing(8)
        self.form.setLabelAlignment(Qt.AlignLeft)
        return self.params_box

    def _build_run_section(self) -> QGroupBox:
        box = self._section("Run")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(10, 20, 10, 10)
        hint = QLabel("The active window is used as input. Choose a destination in the workspace bar.")
        hint.setWordWrap(True)
        hint.setObjectName("sidebarHint")
        self.live_checkbox = QCheckBox("Live update")
        self.live_checkbox.setChecked(False)
        self.live_checkbox.setToolTip("Re-run the operation automatically when something changes.")
        self.live_checkbox.toggled.connect(self.settings_changed)
        self.wand_checkbox = QCheckBox("Magic Wand View")
        self.wand_checkbox.setToolTip("One large window: click the image to select a region.")
        self.wand_checkbox.setVisible(False)
        self.wand_checkbox.toggled.connect(self.wand_toggled)
        self.run_button = QPushButton("▶  Apply Operation")
        self.run_button.setObjectName("runButton")
        self.run_button.clicked.connect(
            lambda: self.run_requested.emit(self.operation.currentText(), self.parameters())
        )
        layout.addWidget(hint)
        layout.addWidget(self.live_checkbox)
        layout.addWidget(self.wand_checkbox)
        layout.addWidget(self.run_button)
        return box

    def _populate_operations(self, category: str) -> None:
        self.operation.blockSignals(True)
        self.operation.clear()
        self.operation.addItems(OPERATIONS[category])
        self.operation.blockSignals(False)
        self._populate_parameters(self.operation.currentText())

    def _populate_parameters(self, operation: str) -> None:
        self._update_wand_checkbox(operation)
        self._build_parameter_controls(operation)
        self.settings_changed.emit()

    def _update_wand_checkbox(self, operation):
        # The Magic Wand only exists for Region Growing
        is_region_growing = operation == "Region Growing"
        if not is_region_growing and self.wand_checkbox.isChecked():
            self.wand_checkbox.setChecked(False)
        self.wand_checkbox.setVisible(is_region_growing)

    def _build_parameter_controls(self, operation: str) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)
        specs = {
            "Optimal Threshold": [("Max iterations", "max_iter", 100, 1, 1000)],
            "Spectral Threshold": [("Levels", "levels", 3, 2, 10)],
            "Local Threshold": [("Window size", "window_size", 31, 3, 255)],
            "K-Means": [("Clusters", "clusters", 3, 2, 20)],
            "Region Growing": [
                ("Seed X", "seed_x", 0, 0, 10000),
                ("Seed Y", "seed_y", 0, 0, 10000),
                ("Threshold", "threshold", 15, 0, 255),
            ],
            "Agglomerative": [("Clusters", "clusters", 3, 2, 20)],
            "Mean Shift": [("Bandwidth", "bandwidth", 25.0, 1.0, 255.0)],
        }.get(operation, [])
        if not specs:
            empty = QLabel("No parameters required.")
            empty.setObjectName("sidebarHint")
            self.form.addRow(empty)
            return
        for label, name, default, low, high in specs:
            label_widget = QLabel(label)
            label_widget.setObjectName("parameterLabel")
            if name == "max_iter":
                control = ParameterSlider(name, default, low, high)
            else:
                control = QDoubleSpinBox() if isinstance(default, float) else QSpinBox()
                control.setObjectName(name)
                control.setRange(low, high)
                control.setValue(default)
            self.form.addRow(label_widget, control)
            self._watch_control(control)
        if operation == "Local Threshold":
            method_label = QLabel("Method")
            method_label.setObjectName("parameterLabel")
            method_box = QComboBox()
            method_box.setObjectName("method")
            method_box.addItems(["mean", "gaussian"])
            self.form.addRow(method_label, method_box)
            self._watch_control(method_box)

    def _watch_control(self, control):
        if isinstance(control, ParameterSlider):
            control.slider.valueChanged.connect(self.settings_changed)
        elif isinstance(control, QComboBox):
            control.currentTextChanged.connect(self.settings_changed)
        else:
            control.valueChanged.connect(self.settings_changed)

    def live_enabled(self):
        return self.live_checkbox.isChecked()

    def set_seed(self, x: int, y: int) -> bool:
        """Set Region Growing's seed controls after an image click."""
        seed_x = self.params_box.findChild(QSpinBox, "seed_x")
        seed_y = self.params_box.findChild(QSpinBox, "seed_y")
        if seed_x is None or seed_y is None:
            return False
        seed_x.setValue(x)
        seed_y.setValue(y)
        return True

    def parameters(self) -> dict:
        values = {}
        for index in range(self.form.rowCount()):
            field = self.form.itemAt(index, QFormLayout.FieldRole).widget()
            if field is not None and field.objectName():
                values[field.objectName()] = (
                    field.currentText() if isinstance(field, QComboBox) else field.value()
                )
        return values