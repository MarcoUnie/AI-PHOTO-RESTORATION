"""Image export helpers."""

from pathlib import Path

from PIL import Image


class ImageExporter:
    @staticmethod
    def save(image: Image.Image, path: str | Path, quality: int = 95) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        suffix = output.suffix.lower()
        if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
            raise ValueError(f"Formato de exportación no admitido: {suffix}")
        kwargs = {"quality": quality} if suffix in {".jpg", ".jpeg", ".webp"} else {}
        image.save(output, **kwargs)
        return output
