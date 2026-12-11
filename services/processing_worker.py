"""PySide6 worker for off-main-thread processing."""

from pathlib import Path
from typing import Iterable

import cv2
from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Signal

from services.restoration_pipeline import RestorationPipeline


class WorkerSignals(QObject):
    progress = Signal(int)
    status = Signal(str)
    result_ready = Signal(object)
    failed = Signal(str)
    finished = Signal()


class ProcessingWorker(QRunnable):
    def __init__(self, source: Image.Image, tasks: Iterable[str], model_cache_dir: Path) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.signals = WorkerSignals()
        self.source = source.copy()
        self.tasks = list(tasks)
        self.model_cache_dir = model_cache_dir
        self._cancelled = False

    def run(self) -> None:
        try:
            if not self.tasks:
                raise ValueError("No hay tareas seleccionadas")
            pipeline = RestorationPipeline(self.model_cache_dir)
            image = self.source.copy()
            self.signals.progress.emit(1)
            self.signals.status.emit("Analizando imagen")
            for task in self.tasks:
                if self._cancelled:
                    self.signals.status.emit("Procesamiento cancelado")
                    self.signals.finished.emit()
                    return
            image, _ = pipeline.run(
                image,
                self.tasks,
                progress_callback=self._stage_progress,
            )
            self.signals.progress.emit(100)
            self.signals.status.emit("Procesamiento completado")
            self.signals.result_ready.emit(image)
        except (cv2.error, OSError, RuntimeError, ValueError) as exc:
            self.signals.failed.emit(str(exc))
        finally:
            self.signals.finished.emit()

    def cancel(self) -> None:
        self._cancelled = True

    def _stage_progress(self, task: str, value: int) -> None:
        self.signals.progress.emit(value)
        self.signals.status.emit(f"Aplicando: {task} ({value}%)")

    @property
    def progress(self):
        return self.signals.progress

    @property
    def status(self):
        return self.signals.status

    @property
    def result_ready(self):
        return self.signals.result_ready

    @property
    def failed(self):
        return self.signals.failed

    @property
    def finished(self):
        return self.signals.finished
