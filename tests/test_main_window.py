import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QPushButton
from PIL import Image

from config.settings import Settings
from services.processing_worker import ProcessingWorker
from ui.main_window import MainWindow


def test_tool_buttons_dispatch_their_tasks_and_all_tasks():
    app = QApplication.instance() or QApplication([])
    calls = []

    class TestWindow(MainWindow):
        def process_single_task(self, task):
            calls.append(task)

        def process_all_tasks(self):
            calls.append("all")

    window = TestWindow(Settings.load())
    buttons = {button.text(): button for button in window.findChildren(QPushButton)}

    for label in (
        "Desenfocar fotografía",
        "Reparar zonas",
        "Mejorar rostro",
        "Colorear fotografía",
        "Restaurar todo",
    ):
        buttons[label].click()

    assert calls == ["restore", "inpaint", "face_restore", "colorize", "all"]
    window.close()


def test_progress_bar_starts_at_one_percent():
    app = QApplication.instance() or QApplication([])
    window = MainWindow(Settings.load())

    assert window.progress_bar.minimum() == 0
    assert window.progress_bar.maximum() == 100
    assert window.progress_bar.value() == 0
    window._processing_progress(1)
    assert window.progress_bar.value() == 1
    assert window.progress_bar.format() == "1%"
    window.close()


def test_worker_is_kept_alive_until_processing_finishes():
    app = QApplication.instance() or QApplication([])
    window = MainWindow(Settings.load())
    window._worker = ProcessingWorker(
        Image.new("RGB", (32, 32), "gray"),
        ["restore"],
        Settings.load().model_cache_dir,
    )

    assert window._worker is not None
    window._processing_finished()
    assert window._worker is not None
    window._cleanup_worker()
    assert window._worker is None
    window.close()
