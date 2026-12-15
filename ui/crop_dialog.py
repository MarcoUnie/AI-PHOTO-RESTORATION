"""Dialog for selecting a manual crop region."""

import math

from PIL import Image
from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


def crop_to_selection(
    image: Image.Image,
    selection: QRect,
    displayed_size: tuple[int, int],
) -> Image.Image:
    """Map a display-space selection to the source image and crop it."""
    display_width, display_height = displayed_size
    if display_width <= 0 or display_height <= 0 or selection.isEmpty():
        raise ValueError("Selecciona una zona válida para recortar.")

    left, top, right, bottom = selection.normalized().getCoords()
    right += 1
    bottom += 1
    scale_x = image.width / display_width
    scale_y = image.height / display_height
    bounds = (
        max(0, math.floor(left * scale_x)),
        max(0, math.floor(top * scale_y)),
        min(image.width, math.ceil(right * scale_x)),
        min(image.height, math.ceil(bottom * scale_y)),
    )
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        raise ValueError("Selecciona una zona válida para recortar.")
    return image.crop(bounds)


class CropImageWidget(QWidget):
    selection_changed = Signal(bool)

    def __init__(self, image: Image.Image, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        rgb = image.convert("RGB")
        raw = rgb.tobytes("raw", "RGB")
        source = QImage(
            raw,
            rgb.width,
            rgb.height,
            rgb.width * 3,
            QImage.Format.Format_RGB888,
        ).copy()
        self._pixmap = QPixmap.fromImage(source).scaled(
            900,
            620,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._selection: QRect | None = None
        self._anchor = None
        self.setFixedSize(self._pixmap.size())
        self.setCursor(Qt.CursorShape.CrossCursor)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._pixmap)
        if self._selection is not None and not self._selection.isNull():
            painter.fillRect(self._selection, QColor(88, 125, 255, 65))
            painter.setPen(QPen(QColor(112, 145, 255), 2))
            painter.drawRect(self._selection)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._anchor = event.position().toPoint()
        self._selection = QRect(self._anchor, self._anchor)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._anchor is None:
            return
        self._selection = QRect(self._anchor, event.position().toPoint()).normalized()
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._anchor is None:
            return
        self._selection = QRect(self._anchor, event.position().toPoint()).normalized()
        self._anchor = None
        valid = self._selection.width() >= 2 and self._selection.height() >= 2
        if not valid:
            self._selection = None
        self.selection_changed.emit(valid)
        self.update()

    def crop(self, image: Image.Image) -> Image.Image:
        if self._selection is None:
            raise ValueError("Selecciona una zona válida para recortar.")
        return crop_to_selection(
            image,
            self._selection,
            (self._pixmap.width(), self._pixmap.height()),
        )


class CropDialog(QDialog):
    def __init__(self, image: Image.Image, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Recortar fotografía")
        self._image = image.copy()
        self._image_widget = CropImageWidget(self._image)
        self._crop_button = QPushButton("Aplicar recorte")
        self._crop_button.setEnabled(False)
        self._crop_button.clicked.connect(self.accept)
        cancel_button = QPushButton("Cancelar")
        cancel_button.clicked.connect(self.reject)

        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(cancel_button)
        buttons.addWidget(self._crop_button)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Arrastra sobre la imagen para seleccionar el recorte."))
        layout.addWidget(self._image_widget, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addLayout(buttons)
        self._image_widget.selection_changed.connect(self._crop_button.setEnabled)

    def cropped_image(self) -> Image.Image | None:
        if self.result() != QDialog.DialogCode.Accepted:
            return None
        return self._image_widget.crop(self._image)
