"""Application entry point."""

import sys

from PySide6.QtWidgets import QApplication

from config.settings import Settings
from ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("AI Photo Restoration")
    app.setOrganizationName("AI Photo Restoration")

    settings = Settings.load()
    window = MainWindow(settings)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
