"""Safe image loading helpers."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class LoadedImage:
    path: Path
    image: Image.Image


class ImageLoader:
    @staticmethod
    def load(path: str | Path) -> LoadedImage:
        image_path = Path(path)
        if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Formato no admitido: {image_path.suffix}")
        try:
            with Image.open(image_path) as opened:
                opened.verify()
            image = Image.open(image_path)
            image.load()
            return LoadedImage(image_path, image.convert("RGB"))
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"No se pudo abrir la imagen: {image_path}") from exc
