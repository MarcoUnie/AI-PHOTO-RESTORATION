"""Resizable image canvas."""

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QScrollArea


class ImageViewer(QScrollArea):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.title = title
        self.label = QLabel("Sin imagen")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setMinimumSize(280, 280)
        self.label.setScaledContents(False)
        self.setWidget(self.label)
        self.setWidgetResizable(True)
        self.setStyleSheet("border: 1px solid #34384a; border-radius: 8px;")

    def set_pillow_image(self, image: Image.Image | None) -> None:
        if image is None:
            self.label.setPixmap(QPixmap())
            self.label.setText("Sin imagen")
            return
        rgb = image.convert("RGB")
        data = rgb.tobytes("raw", "RGB")
        qimage = QImage(data, rgb.width, rgb.height, rgb.width * 3, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage.copy())
        self.label.setPixmap(pixmap)
        self.label.setText("")
