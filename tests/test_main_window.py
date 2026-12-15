import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog, QPushButton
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
        "Colorear fotografía",
        "Restaurar todo",
    ):
        buttons[label].click()

    assert calls == ["restore", "inpaint", "colorize", "all"]
    assert "Mejorar rostro" not in buttons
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


def test_image_is_loaded_without_automatic_cropping(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(Settings.load())
    image_path = tmp_path / "scan.png"
    image = Image.new("RGB", (200, 160), "white")
    image.paste(Image.new("RGB", (100, 80), "navy"), (50, 40))

    loaded_image = type("LoadedImage", (), {"path": image_path, "image": image})

    monkeypatch.setattr(
        "ui.main_window.QFileDialog.getOpenFileName",
        lambda *args: (str(image_path), ""),
    )
    monkeypatch.setattr("ui.main_window.ImageLoader.load", lambda filename: loaded_image)

    window.import_image()

    assert window.input_image.size == (200, 160)
    assert window.crop_button.isEnabled()
    window.close()


def test_manual_crop_updates_input_preview_and_clears_result(monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(Settings.load())
    window.show()
    app.processEvents()
    window.input_image = Image.new("RGB", (200, 160), "white")
    cropped = Image.new("RGB", (80, 60), "navy")

    class AcceptedCropDialog:
        def __init__(self, image, parent):
            pass

        def exec(self):
            return QDialog.DialogCode.Accepted

        def cropped_image(self):
            return cropped

    monkeypatch.setattr("ui.main_window.CropDialog", AcceptedCropDialog)

    window.crop_image()

    assert window.input_image.size == (80, 60)
    assert window.processed_image is None
    assert window.input_viewer.label.pixmap().isNull() is False
    assert window.processed_viewer.label.pixmap().isNull()
    window.close()


def test_processing_uses_the_cropped_preprocessing_input(monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = MainWindow(Settings.load())
    window.input_image = Image.new("RGB", (80, 60), "navy")
    window.task_checks["restore"].setChecked(True)
    captured = {}

    class SignalStub:
        def connect(self, callback):
            pass

    class WorkerStub:
        def __init__(self, source, tasks, model_cache_dir):
            captured["source"] = source.copy()
            captured["tasks"] = tasks
            self.failed = SignalStub()
            self.progress = SignalStub()
            self.status = SignalStub()
            self.result_ready = SignalStub()
            self.finished = SignalStub()

    class ThreadPoolStub:
        def start(self, worker):
            captured["worker"] = worker

    monkeypatch.setattr("ui.main_window.ProcessingWorker", WorkerStub)
    monkeypatch.setattr(
        "ui.main_window.QThreadPool.globalInstance",
        lambda: ThreadPoolStub(),
    )

    window.start_processing()

    assert captured["source"].size == (80, 60)
    assert captured["tasks"] == ["restore"]
    window.close()
