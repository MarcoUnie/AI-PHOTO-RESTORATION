"""PySide6 worker for off-main-thread processing."""

from pathlib import Path
from typing import Iterable

from PIL import Image
from PySide6.QtCore import QObject, Signal, Slot


class ProcessingWorker(QObject):
    progress = Signal(int)
    status = Signal(str)
    result_ready = Signal(object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, source: Image.Image, tasks: Iterable[str]) -> None:
        super().__init__()
        self.source = source.copy()
        self.tasks = list(tasks)
        self._cancelled = False

    @Slot()
    def run(self) -> None:
        try:
            if not self.tasks:
                raise ValueError("No hay tareas seleccionadas")
            image = self.source.copy()
            for index, task in enumerate(self.tasks, start=1):
                if self._cancelled:
                    self.status.emit("Procesamiento cancelado")
                    self.finished.emit()
                    return
                self.status.emit(f"Preparando: {task}")
                # No model is simulated or substituted for a real AI operation.
                raise RuntimeError(
                    f"La tarea '{task}' no está disponible: ningún modelo ha sido integrado y probado."
                )
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()

    def cancel(self) -> None:
        self._cancelled = True
