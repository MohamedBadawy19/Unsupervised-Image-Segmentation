"""Application entry point."""
from __future__ import annotations

import sys

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from gui.main_window import MainWindow


def apply_theme(app: QApplication) -> None:
    """Apply the familiar Catppuccin-inspired dark theme used by prior tasks."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#181825"))
    palette.setColor(QPalette.WindowText, QColor("#cdd6f4"))
    palette.setColor(QPalette.Base, QColor("#11111b"))
    palette.setColor(QPalette.Text, QColor("#cdd6f4"))
    palette.setColor(QPalette.Button, QColor("#313244"))
    palette.setColor(QPalette.ButtonText, QColor("#cdd6f4"))
    palette.setColor(QPalette.Highlight, QColor("#89b4fa"))
    app.setPalette(palette)
    app.setStyleSheet("""
        QWidget { background:#181825; color:#cdd6f4; font-family:'Segoe UI'; font-size:12px; }
        QPushButton, QComboBox, QSpinBox, QDoubleSpinBox { background:#313244; border:1px solid #45475a; border-radius:5px; padding:6px; }
        QPushButton:hover, QComboBox:hover { border-color:#89b4fa; background:#45475a; }
        QPushButton#runButton { background:#89b4fa; color:#11111b; font-weight:bold; padding:9px; }
        QGroupBox { border:1px solid #313244; border-radius:5px; margin-top:10px; padding-top:10px; color:#89b4fa; font-weight:bold; }
        QGroupBox::title { left:8px; padding:0 4px; }
        QMenuBar, QMenu { background:#11111b; }
    """)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Unsupervised Image Segmentation")
    apply_theme(app)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
