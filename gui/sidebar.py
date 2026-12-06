"""Operation selector and parameter controls."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QFrame,
                               QGroupBox, QHBoxLayout, QLabel, QPushButton, QSlider,
                               QSpinBox, QVBoxLayout, QWidget)


OPERATIONS = {
    "Thresholding": ["Optimal Threshold", "Otsu", "Spectral Threshold", "Local Threshold"],
    "Segmentation": ["K-Means", "Region Growing", "Agglomerative", "Mean Shift"],
}


class ParameterSlider(QWidget):
    """Horizontal integer slider that displays its current value."""

    def __init__(self, name: str, default: int, low: int, high: int) -> None:
        super().__init__()
        self.setObjectName(name)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(low, high)
        self.slider.setValue(default)
        self.value_label = QLabel(str(default))
        self.slider.valueChanged.connect(lambda value: self.value_label.setText(str(value)))
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.value_label)

    def value(self) -> int:
        return self.slider.value()


class Sidebar(QFrame):
    """Sidebar exposing every project operation and its basic parameters."""
    run_requested = Signal(str, dict)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(285)
        self.setStyleSheet("QFrame { background:#1e1e2e; border:1px solid #313244; border-radius:6px; }")
        layout = QVBoxLayout(self)
        self.category = QComboBox()
        self.category.addItems(OPERATIONS)
        self.operation = QComboBox()
        self.form = QFormLayout()
        self.params_box = QGroupBox("Parameters")
        self.params_box.setLayout(self.form)
        self.run_button = QPushButton("Run Operation")
        self.run_button.setObjectName("runButton")
        layout.addWidget(self.category)
        layout.addWidget(self.operation)
        layout.addWidget(self.params_box)
        layout.addStretch(1)
        layout.addWidget(self.run_button)
        self.category.currentTextChanged.connect(self._populate_operations)
        self.operation.currentTextChanged.connect(self._populate_parameters)
        self.run_button.clicked.connect(lambda: self.run_requested.emit(self.operation.currentText(), self.parameters()))
        self._populate_operations(self.category.currentText())

    def _populate_operations(self, category: str) -> None:
        self.operation.blockSignals(True)
        self.operation.clear()
        self.operation.addItems(OPERATIONS[category])
        self.operation.blockSignals(False)
        self._populate_parameters(self.operation.currentText())

    def _populate_parameters(self, operation: str) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)
        specs = {
            "Optimal Threshold": [("Max Iterations", "max_iter", 100, 1, 1000)],
            "Spectral Threshold": [("Levels", "levels", 3, 2, 10)],
            "Local Threshold": [("Window Size", "window_size", 31, 3, 255)],
            "K-Means": [("Clusters", "clusters", 3, 2, 20)],
            "Region Growing": [("Seed X", "seed_x", 0, 0, 10000), ("Seed Y", "seed_y", 0, 0, 10000), ("Threshold", "threshold", 15, 0, 255)],
            "Agglomerative": [("Clusters", "clusters", 3, 2, 20)],
            "Mean Shift": [("Bandwidth", "bandwidth", 25.0, 1.0, 255.0)],
        }.get(operation, [])
        for label, name, default, low, high in specs:
            if name == "max_iter":
                control = ParameterSlider(name, default, low, high)
            else:
                control = QDoubleSpinBox() if isinstance(default, float) else QSpinBox()
                control.setObjectName(name)
                control.setRange(low, high)
                control.setValue(default)
            self.form.addRow(label, control)

    def set_seed(self, x, y):
        # Returns False when Region Growing is not the selected operation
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
            values[field.objectName()] = field.value()
        return values

