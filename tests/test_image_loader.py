from PIL import Image

from core.image_loader import ImageLoader


def test_loads_rgb_image(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (32, 16), "red").save(path)

    loaded = ImageLoader.load(path)

    assert loaded.image.mode == "RGB"
    assert loaded.image.size == (32, 16)


def test_rejects_unknown_extension(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("not an image", encoding="utf-8")

    try:
        ImageLoader.load(path)
    except ValueError:
        return
    raise AssertionError("Se esperaba ValueError")
