"""Main application window."""

from pathlib import Path

from PIL import Image
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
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
from ui.crop_dialog import CropDialog
from ui.image_viewer import ImageViewer


class MainWindow(QMainWindow):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.settings = settings
        self.model_manager = ModelManager(settings.model_cache_dir)
        self.input_image: Image.Image | None = None
        self.processed_image: Image.Image | None = None
        self._worker: ProcessingWorker | None = None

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
        self.crop_button = QPushButton("Recortar imagen")
        self.crop_button.setObjectName("toolButton")
        self.crop_button.setEnabled(False)
        self.crop_button.clicked.connect(self.crop_image)
        tools.addWidget(self.crop_button)

        tool_actions = (
            ("restore", "Desenfocar fotografía"),
            ("inpaint", "Reparar zonas"),
            ("colorize", "Colorear fotografía"),
        )
        for task, text in tool_actions:
            button = QPushButton(text)
            button.setObjectName("toolButton")
            button.clicked.connect(
                lambda checked=False, task_name=task: self.process_single_task(task_name)
            )
            tools.addWidget(button)

        all_button = QPushButton("Restaurar todo")
        all_button.setObjectName("allButton")
        all_button.clicked.connect(self.process_all_tasks)
        tools.addWidget(all_button)
        tools.addStretch()

        left_panel = QWidget()
        left_panel.setFixedWidth(190)
        left_panel.setLayout(tools)
        layout.addWidget(left_panel)

        center = QVBoxLayout()
        viewers = QHBoxLayout()
        input_column = QVBoxLayout()
        input_column.addWidget(QLabel("Entrada (antes de procesar)"))
        self.input_viewer = ImageViewer("Entrada")
        input_column.addWidget(self.input_viewer)
        viewers.addLayout(input_column)

        result_column = QVBoxLayout()
        result_column.addWidget(QLabel("Resultado procesado"))
        self.processed_viewer = ImageViewer("Procesada")
        result_column.addWidget(self.processed_viewer)
        viewers.addLayout(result_column)
        center.addLayout(viewers)
        center_widget = QWidget()
        center_widget.setLayout(center)
        layout.addWidget(center_widget, 1)

        options = QVBoxLayout()
        options.addWidget(QLabel("Procesamiento"))
        self.task_checks = {}
        labels = (
            ("restore", "Restaurar fotografía"),
            ("inpaint", "Reparar zonas"),
            ("colorize", "Colorear fotografía"),
        )
        for key, label in labels:
            check = QCheckBox(label)
            self.task_checks[key] = check
            options.addWidget(check)

        options.addWidget(QLabel("Orden fijo"))
        options.addWidget(QLabel("1. Desenfoque\n2. Reparación\n3. Colorización"))

        self.process_button = QPushButton("Iniciar procesamiento")
        self.process_button.clicked.connect(self.start_processing)
        options.addWidget(self.process_button)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        options.addWidget(self.progress_bar)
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
            #allButton { font-weight: 700; background: #5450a5; }
            QCheckBox { spacing: 8px; }
            QStatusBar { background: #202230; }
            """
        )

    def import_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar fotografía",
            "",
            "Imágenes (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)",
        )
        if not filename:
            return
        try:
            loaded = ImageLoader.load(filename)
            self.input_image = loaded.image.copy()
            self.processed_image = None
            self.input_viewer.set_pillow_image(self.input_image)
            self.processed_viewer.set_pillow_image(None)
            self.crop_button.setEnabled(True)
            self.status_label.setText("Fotografía cargada")
            self.statusBar().showMessage(
                f"{loaded.path.name} - {loaded.image.width} x {loaded.image.height}"
            )
        except ValueError as exc:
            QMessageBox.critical(self, "Error al abrir", str(exc))

    def crop_image(self) -> None:
        if self.input_image is None:
            return
        dialog = CropDialog(self.input_image, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        cropped = dialog.cropped_image()
        if cropped is None:
            return
        self.input_image = cropped
        self.processed_image = None
        self.input_viewer.set_pillow_image(cropped)
        self.processed_viewer.set_pillow_image(None)
        self.status_label.setText("Fotografía recortada")
        self.statusBar().showMessage(
            f"Entrada recortada - {cropped.width} x {cropped.height}"
        )

    def save_image(self) -> None:
        if self.processed_image is None:
            QMessageBox.information(self, "Guardar", "No hay una imagen procesada.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar fotografía",
            str(self.settings.export_dir / "resultado.png"),
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;WEBP (*.webp)",
        )
        if not filename:
            return
        try:
            ImageExporter.save(self.processed_image, filename)
            self.statusBar().showMessage(f"Guardado: {filename}")
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Error al guardar", str(exc))

    def start_processing(self) -> None:
        if self.input_image is None:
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
        self.progress_bar.setValue(1)
        self.progress_bar.setFormat("1%")
        self.status_label.setText("Procesando")
        worker = ProcessingWorker(
            self.input_image,
            flow.ordered_tasks(),
            self.settings.model_cache_dir,
        )
        self._worker = worker
        worker.failed.connect(self._processing_failed)
        worker.progress.connect(self._processing_progress)
        worker.status.connect(self.status_label.setText)
        worker.result_ready.connect(self._processing_result)
        worker.finished.connect(self._processing_finished)
        worker.finished.connect(self._cleanup_worker)
        QThreadPool.globalInstance().start(worker)

    def process_single_task(self, task: str) -> None:
        for key, check in self.task_checks.items():
            check.setChecked(key == task)
        self.start_processing()

    def process_all_tasks(self) -> None:
        for check in self.task_checks.values():
            check.setChecked(True)
        self.start_processing()

    def _processing_failed(self, message: str) -> None:
        QMessageBox.warning(self, "Modelo no disponible", message)
        self.status_label.setText("No disponible")
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Sin completar")

    def _processing_progress(self, value: int) -> None:
        self.progress_bar.setValue(value)
        self.progress_bar.setFormat(f"{value}%")
        self.statusBar().showMessage(f"Procesamiento: {value}%")

    def _processing_result(self, image: Image.Image) -> None:
        self.processed_image = image
        self.processed_viewer.set_pillow_image(image)
        self.status_label.setText("Procesamiento completado")
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("100%")

    def _processing_finished(self) -> None:
        self.process_button.setEnabled(True)

    def _cleanup_worker(self) -> None:
        self._worker = None
        self._worker = None