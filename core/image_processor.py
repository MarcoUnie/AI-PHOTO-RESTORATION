"""Small, deterministic image operations used by the interface."""

from PIL import Image, ImageFilter


def resize_to_width(image: Image.Image, width: int) -> Image.Image:
    if width <= 0:
        return image.copy()
    height = max(1, round(image.height * width / image.width))
    return image.resize((width, height), Image.Resampling.LANCZOS)


def apply_preview_sharpness(image: Image.Image, strength: float) -> Image.Image:
    """Useful for preview only; it is not an AI restoration operation."""
    if strength <= 0:
        return image.copy()
    return image.filter(ImageFilter.UnsharpMask(radius=2, percent=int(strength * 150), threshold=3))
