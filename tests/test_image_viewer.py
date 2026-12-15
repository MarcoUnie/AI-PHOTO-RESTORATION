import os

from PIL import Image
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ui.image_viewer import ImageViewer


def test_large_image_fits_preview_without_changing_aspect_ratio():
    app = QApplication.instance() or QApplication([])
    viewer = ImageViewer("Entrada")
    viewer.resize(420, 320)
    viewer.show()
    app.processEvents()

    viewer.set_pillow_image(Image.new("RGB", (1600, 900), "navy"))
    app.processEvents()

    displayed = viewer.label.pixmap().size()
    viewport = viewer.viewport().size()
    assert displayed.width() <= viewport.width()
    assert displayed.height() <= viewport.height()
    assert abs(displayed.width() / displayed.height() - 16 / 9) < 0.02
    viewer.close()
