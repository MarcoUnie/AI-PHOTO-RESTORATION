"""Main application window."""

from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from config.settings import Settings
from core.image_loader import ImageLoader
from core.image_exporter import ImageExporter
from models.model_manager import ModelManager
from services.processing_worker import ProcessingWorker
from services.restoration_service import RestorationFlow
from ui.image_viewer import ImageViewer


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.settings = settings
        self.model_manager = ModelManager(settings.model_cache_dir)
        self.original_image: Image.Image | None = None
        self.processed_image: Image.Image | None = None
        self._worker_thread: QThread | None = None

        self.setWindowTitle("AI PHOTO RESTORATION")
        self.resize(1280, 800)
        self._build_ui()
        self._apply_style()

    def _build_ui(self) -> None:
        toolbar = QToolBar("Principal")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        import_action = toolbar.addAction("Importar")
        import_action.triggered.connect(self.import_image)
        save_action = toolbar.addAction("Guardar")
        save_action.triggered.connect(self.save_image)
        toolbar.addSeparator()
        self.status_label = QLabel("Listo")
        toolbar.addWidget(self.status_label)

        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(12, 12, 12, 12)

        tools = QVBoxLayout()
        tools.addWidget(QLabel("Herramientas"))
        for text in ("Restaurar fotografía", "Colorear fotografía", "Mejorar rostro",
                     "Aumentar resolución", "Reconstruir zonas"):
            button = QPushButton(text)
            button.setObjectName("toolButton")
            tools.addWidget(button)
        tools.addStretch()

        left_panel = QWidget()
        left_panel.setFixedWidth(190)
        left_panel.setLayout(tools)
        layout.addWidget(left_panel)

        center = QVBoxLayout()
        viewers = QHBoxLayout()
        self.original_viewer = ImageViewer("Original")
        self.processed_viewer = ImageViewer("Procesada")
        viewers.addWidget(self.original_viewer)
        viewers.addWidget(self.processed_viewer)
        center.addLayout(viewers)
        center_widget = QWidget()
        center_widget.setLayout(center)
        layout.addWidget(center_widget, 1)

        options = QVBoxLayout()
        options.addWidget(QLabel("Procesamiento"))
        self.task_checks = {}
        labels = (
            ("restore", "Restaurar fotografía"),
            ("colorize", "Colorear fotografía"),
            ("face_restore", "Mejorar rostro"),
            ("super_resolution", "Aumentar resolución"),
            ("inpaint", "Reconstruir zonas"),
        )
        for key, label in labels:
            check = QCheckBox(label)
            self.task_checks[key] = check
            options.addWidget(check)

        options.addWidget(QLabel("Modelo"))
        self.model_combo = QComboBox()
        for info in self.model_manager.list_models():
            availability = "disponible" if info.integrated else "no integrado"
            self.model_combo.addItem(f"{info.name} — {availability}", info.key)
        options.addWidget(self.model_combo)

        self.process_button = QPushButton("Iniciar procesamiento")
        self.process_button.clicked.connect(self.start_processing)
        options.addWidget(self.process_button)
        options.addStretch()

        right_panel = QWidget()
        right_panel.setFixedWidth(220)
        right_panel.setLayout(options)
        layout.addWidget(right_panel)

        self.setCentralWidget(root)
        status = QStatusBar()
        self.setStatusBar(status)
        status.showMessage("Esperando una imagen")

    def _apply_style(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #171923; color: #ecedff; font-size: 13px; }
            QToolBar { background: #202230; border: none; padding: 8px; spacing: 8px; }
            QPushButton { background: #2d3145; border: 1px solid #41465f; border-radius: 8px;
                          padding: 9px; text-align: left; }
            QPushButton:hover { background: #3a4060; border-color: #7774e7; }
            #toolButton { font-weight: 600; }
            QCheckBox { spacing: 8px; }
            QComboBox { background: #252938; border: 1px solid #41465f; border-radius: 6px; padding: 7px; }
            QStatusBar { background: #202230; }
            """
        )

    def import_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar fotografía", "", "Imágenes (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)"
        )
        if not filename:
            return
        try:
            loaded = ImageLoader.load(filename)
            self.original_image = loaded.image
            self.processed_image = None
            self.original_viewer.set_pillow_image(self.original_image)
            self.processed_viewer.set_pillow_image(None)
            self.status_label.setText("Imagen cargada")
            self.statusBar().showMessage(
                f"{loaded.path.name} - {loaded.image.width} x {loaded.image.height}"
            )
        except ValueError as exc:
            QMessageBox.critical(self, "Error al abrir", str(exc))

    def save_image(self) -> None:
        if self.processed_image is None:
            QMessageBox.information(self, "Guardar", "No hay una imagen procesada.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Guardar fotografía", str(self.settings.export_dir / "resultado.png"),
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;WEBP (*.webp)"
        )
        if not filename:
            return
        try:
            ImageExporter.save(self.processed_image, filename)
            self.statusBar().showMessage(f"Guardado: {filename}")
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Error al guardar", str(exc))

    def start_processing(self) -> None:
        if self.original_image is None:
            QMessageBox.information(self, "Procesamiento", "Importa una fotografía primero.")
            return
        names = [key for key, check in self.task_checks.items() if check.isChecked()]
        try:
            flow = RestorationFlow.from_names(names)
        except ValueError as exc:
            QMessageBox.warning(self, "Configuración", str(exc))
            return
        if not names:
            QMessageBox.information(self, "Procesamiento", "Selecciona al menos una tarea.")
            return

        self.process_button.setEnabled(False)
        self.status_label.setText("Procesando")
        self._worker_thread = QThread(self)
        worker = ProcessingWorker(self.original_image, names)
        worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(worker.run)
        worker.failed.connect(self._processing_failed)
        worker.finished.connect(self._processing_finished)
        worker.finished.connect(self._worker_thread.quit)
        worker.finished.connect(worker.deleteLater)
        self._worker_thread.finished.connect(self._worker_thread.deleteLater)
        self._worker_thread.start()

    def _processing_failed(self, message: str) -> None:
        QMessageBox.warning(self, "Modelo no disponible", message)
        self.status_label.setText("No disponible")

    def _processing_finished(self) -> None:
        self.process_button.setEnabled(True)
