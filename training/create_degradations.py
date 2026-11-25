"""Create artificial degradation pairs locally."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def add_gaussian_noise(image: np.ndarray, sigma: float) -> np.ndarray:
    noise = np.random.normal(0, sigma, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_jpeg_compression(image: np.ndarray, quality: int) -> np.ndarray:
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        raise RuntimeError("No se pudo codificar la imagen")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def add_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel_size = max(1, kernel_size | 1)
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--noise", type=float, default=12.0)
    parser.add_argument("--jpeg-quality", type=int, default=55)
    parser.add_argument("--blur", type=int, default=3)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in args.input_dir.rglob("*"):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}:
            continue
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        degraded = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        degraded = add_gaussian_noise(degraded, args.noise)
        degraded = add_blur(degraded, args.blur)
        degraded = add_jpeg_compression(degraded, args.jpeg_quality)
        output = args.output_dir / f"{path.stem}_damaged.jpg"
        cv2.imwrite(str(output), degraded)
        count += 1
    print(f"Se generaron {count} imágenes deterioradas en: {args.output_dir}")


if __name__ == "__main__":
    main()
