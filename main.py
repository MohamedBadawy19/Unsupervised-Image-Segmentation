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
        QWidget { background:#181825; color:#cdd6f4; font-family:'Segoe UI', Arial, sans-serif; font-size:12px; }
        QScrollArea { background:#11111b; border:1px solid #313244; border-radius:8px; }
        QWidget#sidebarBody { background:#11111b; }
        QLabel#sidebarTitle { color:#89b4fa; font-size:14px; font-weight:700; letter-spacing:1px; padding-top:4px; }
        QLabel#sidebarSubtitle, QLabel#sidebarHint { color:#a6adc8; font-size:11px; }
        QLabel#fieldLabel { color:#6c7086; font-size:10px; font-weight:700; letter-spacing:.8px; }
        QLabel#parameterLabel { color:#cdd6f4; }
        QFrame#workspaceHeader { background:#11111b; border:1px solid #313244; border-radius:8px; }
        QLabel#workspaceTitle { color:#cdd6f4; font-weight:700; font-size:13px; letter-spacing:.8px; }
        QLabel#workspaceSubtitle { color:#6c7086; font-size:11px; padding-left:10px; }
        QLabel#workspaceHint { color:#6c7086; font-size:11px; font-style:italic; }
        QFrame#workspaceToolbar { background:#1e1e2e; border:1px solid #313244; border-radius:7px; }
        QPushButton, QComboBox, QSpinBox, QDoubleSpinBox { background:#313244; border:1px solid #45475a; border-radius:5px; padding:6px 8px; min-height:18px; }
        QPushButton:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color:#89b4fa; background:#45475a; }
        QPushButton:pressed { background:#585b70; }
        QPushButton:disabled { color:#6c7086; background:#1e1e2e; border-color:#313244; }
        QPushButton#runButton { background:#89b4fa; color:#11111b; border:none; font-weight:700; padding:10px; }
        QPushButton#runButton:hover { background:#b4d0fb; }
        QGroupBox#sidebarSection { border:1px solid #313244; border-radius:7px; margin-top:10px; padding-top:8px; color:#89b4fa; font-size:11px; font-weight:700; }
        QGroupBox#sidebarSection::title { subcontrol-origin:margin; left:8px; padding:0 4px; }
        QSlider::groove:horizontal { height:4px; background:#313244; border-radius:2px; }
        QSlider::sub-page:horizontal { background:#89b4fa; border-radius:2px; }
        QSlider::handle:horizontal { width:12px; margin:-4px 0; background:#cdd6f4; border:1px solid #89b4fa; border-radius:6px; }
        QScrollBar:vertical { width:8px; background:#11111b; margin:2px; }
        QScrollBar::handle:vertical { background:#45475a; min-height:24px; border-radius:4px; }
        QMenuBar, QMenu { background:#11111b; border-color:#313244; }
        QStatusBar { background:#11111b; color:#a6adc8; border-top:1px solid #313244; }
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
