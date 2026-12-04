"""Operation selector and parameter controls."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QFrame,
                               QGroupBox, QPushButton, QSpinBox, QVBoxLayout, QWidget)


OPERATIONS = {
    "Thresholding": ["Optimal Threshold", "Otsu", "Spectral Threshold", "Local Threshold"],
    "Segmentation": ["K-Means", "Region Growing", "Agglomerative", "Mean Shift"],
}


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
            "Spectral Threshold": [("Levels", "levels", 3, 2, 10)],
            "Local Threshold": [("Window Size", "window_size", 31, 3, 255)],
            "K-Means": [("Clusters", "clusters", 3, 2, 20)],
            "Region Growing": [("Seed X", "seed_x", 0, 0, 10000), ("Seed Y", "seed_y", 0, 0, 10000), ("Threshold", "threshold", 15, 0, 255)],
            "Agglomerative": [("Clusters", "clusters", 3, 2, 20)],
            "Mean Shift": [("Bandwidth", "bandwidth", 25.0, 1.0, 255.0)],
        }.get(operation, [])
        for label, name, default, low, high in specs:
            control = QDoubleSpinBox() if isinstance(default, float) else QSpinBox()
            control.setObjectName(name)
            control.setRange(low, high)
            control.setValue(default)
            self.form.addRow(label, control)

    def parameters(self) -> dict:
        values = {}
        for index in range(self.form.rowCount()):
            field = self.form.itemAt(index, QFormLayout.FieldRole).widget()
            values[field.objectName()] = field.value()
        return values

