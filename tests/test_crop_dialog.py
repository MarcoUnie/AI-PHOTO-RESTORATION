import os

from PIL import Image
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ui.crop_dialog import CropImageWidget, crop_to_selection


def test_manual_crop_maps_display_selection_to_source_pixels():
    image = Image.new("RGB", (400, 200), "navy")

    cropped = crop_to_selection(image, QRect(20, 10, 49, 39), (200, 100))

    assert cropped.size == (98, 78)


def test_dragging_selects_and_crops_a_manual_region():
    app = QApplication.instance() or QApplication([])
    image = Image.new("RGB", (400, 200), "navy")
    widget = CropImageWidget(image)
    widget.show()

    QTest.mousePress(
        widget,
        Qt.MouseButton.LeftButton,
        pos=QPoint(100, 50),
    )
    QTest.mouseMove(widget, QPoint(299, 149))
    QTest.mouseRelease(
        widget,
        Qt.MouseButton.LeftButton,
        pos=QPoint(299, 149),
    )

    assert widget.crop(image).size == (90, 45)
    widget.close()
