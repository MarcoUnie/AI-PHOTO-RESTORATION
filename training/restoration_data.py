"""Paired clean/degraded images for supervised restoration."""

import io
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


DEGRADATION_TYPES = (
    "gaussian_noise",
    "gaussian_blur",
    "jpeg",
    "low_resolution",
    "scratches",
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def apply_degradation(
    image: np.ndarray,
    kind: str,
    rng: np.random.Generator,
    severity: float | int | None = None,
) -> np.ndarray:
    """Return one controlled RGB degradation without changing image dimensions."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("La degradación requiere una imagen RGB uint8")
    if kind not in DEGRADATION_TYPES:
        raise ValueError(f"Tipo de degradación desconocido: {kind}")

    if kind == "gaussian_noise":
        sigma = float(severity) if severity is not None else float(rng.uniform(8, 30))
        noise = rng.normal(0, sigma, image.shape)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if kind == "gaussian_blur":
        sigma = float(severity) if severity is not None else float(rng.uniform(0.5, 1.8))
        kernel_size = max(3, int(np.ceil(sigma * 4)) | 1)
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=sigma)

    if kind == "jpeg":
        quality = int(severity) if severity is not None else int(rng.integers(25, 71))
        if not 1 <= quality <= 100:
            raise ValueError("La calidad JPEG debe estar entre 1 y 100")
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return np.asarray(compressed.convert("RGB"), dtype=np.uint8).copy()

    if kind == "scratches":
        return add_synthetic_scratches(image, rng, int(severity) if severity is not None else None)[0]

    scale = int(severity) if severity is not None else int(rng.choice((2, 4)))
    if scale < 2:
        raise ValueError("La escala de baja resolución debe ser 2 o mayor")
    height, width = image.shape[:2]
    reduced = Image.fromarray(image).resize(
        (max(1, width // scale), max(1, height // scale)),
        Image.Resampling.BICUBIC,
    )
    restored = reduced.resize((width, height), Image.Resampling.BICUBIC)
    return np.asarray(restored, dtype=np.uint8).copy()


def add_synthetic_scratches(
    image: np.ndarray,
    rng: np.random.Generator,
    count: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Los arañazos requieren una imagen RGB uint8")
    count = int(rng.integers(1, 5)) if count is None else count
    if count < 1:
        raise ValueError("El número de arañazos debe ser positivo")

    height, width = image.shape[:2]
    damaged = image.copy()
    mask = np.zeros((height, width), dtype=np.uint8)
    for _ in range(count):
        start = (int(rng.integers(width)), int(rng.integers(height)))
        length = max(4, int(min(width, height) * rng.uniform(0.08, 0.35)))
        angle = float(rng.uniform(0, np.pi))
        end = (
            int(np.clip(start[0] + np.cos(angle) * length, 0, width - 1)),
            int(np.clip(start[1] + np.sin(angle) * length, 0, height - 1)),
        )
        shade = int(rng.choice((rng.integers(0, 65), rng.integers(190, 256))))
        thickness = int(rng.choice((1, 1, 2)))
        cv2.line(damaged, start, end, (shade, shade, shade), thickness, cv2.LINE_AA)
        cv2.line(mask, start, end, 255, thickness, cv2.LINE_AA)
    return damaged, mask.astype(np.float32) / 255.0


class RestorationDataset(Dataset):
    """Generate a fresh degraded input from each clean training patch."""

    def __init__(
        self,
        clean_dir: str | Path,
        patch_size: int = 64,
        degradation_types: tuple[str, ...] = DEGRADATION_TYPES,
    ) -> None:
        self.clean_dir = Path(clean_dir)
        if self.clean_dir.is_dir():
            self.images = sorted(
                path
                for path in self.clean_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
        else:
            self.images = []
        if not self.images:
            raise FileNotFoundError(f"No hay imágenes limpias en {self.clean_dir}")
        if patch_size < 16:
            raise ValueError("patch_size debe ser como mínimo 16")
        if not degradation_types or any(kind not in DEGRADATION_TYPES for kind in degradation_types):
            raise ValueError("La lista de degradaciones está vacía o contiene tipos desconocidos")
        self.patch_size = patch_size
        self.degradation_types = degradation_types

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.images[index]) as opened:
            clean_image = ImageOps.exif_transpose(opened).convert("RGB")
            width, height = clean_image.size
            if width < self.patch_size or height < self.patch_size:
                clean_image = clean_image.resize(
                    (max(width, self.patch_size), max(height, self.patch_size)),
                    Image.Resampling.BICUBIC,
                )
                width, height = clean_image.size
            left = random.randint(0, width - self.patch_size)
            top = random.randint(0, height - self.patch_size)
            clean_image = clean_image.crop(
                (left, top, left + self.patch_size, top + self.patch_size)
            )

        clean = np.asarray(clean_image, dtype=np.uint8)
        if random.random() < 0.5:
            clean = np.flip(clean, axis=1)
        if random.random() < 0.5:
            clean = np.flip(clean, axis=0)
        if random.random() < 0.5:
            clean = np.rot90(clean)
        clean = np.ascontiguousarray(clean)

        rng = np.random.default_rng(random.getrandbits(64))
        kind = random.choice(self.degradation_types)
        if kind == "scratches":
            degraded, scratch_mask = add_synthetic_scratches(clean, rng)
        else:
            degraded = apply_degradation(clean, kind, rng)
            scratch_mask = np.zeros(clean.shape[:2], dtype=np.float32)
        clean_tensor = torch.from_numpy(clean.transpose(2, 0, 1).copy()).float() / 255.0
        degraded_tensor = torch.from_numpy(degraded.transpose(2, 0, 1).copy()).float() / 255.0
        mask_tensor = torch.from_numpy(scratch_mask.copy())
        return degraded_tensor, clean_tensor, mask_tensor


class GaussianBlurDataset(Dataset):
    """Generate reproducible Gaussian-blur pairs from clean images."""

    def __init__(
        self,
        clean_dir: str | Path,
        patch_size: int = 64,
        sigma_range: tuple[float, float] = (0.8, 1.8),
        seed: int = 42,
        image_paths: list[Path] | None = None,
    ) -> None:
        self.clean_dir = Path(clean_dir)
        if patch_size < 16:
            raise ValueError("patch_size debe ser como mínimo 16")
        if sigma_range[0] <= 0 or sigma_range[1] < sigma_range[0]:
            raise ValueError("sigma-range debe contener valores positivos crecientes")
        if image_paths is not None:
            self.images = sorted(Path(path) for path in image_paths)
        elif self.clean_dir.is_dir():
            self.images = sorted(
                path for path in self.clean_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
        else:
            self.images = []
        if not self.images:
            raise FileNotFoundError(f"No hay imágenes limpias en {self.clean_dir}")
        self.patch_size = patch_size
        self.sigma_range = sigma_range
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch no puede ser negativo")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + index)
        with Image.open(self.images[index]) as opened:
            clean_image = ImageOps.exif_transpose(opened).convert("RGB")
            width, height = clean_image.size
            if width < self.patch_size or height < self.patch_size:
                clean_image = clean_image.resize(
                    (max(width, self.patch_size), max(height, self.patch_size)),
                    Image.Resampling.BICUBIC,
                )
                width, height = clean_image.size
            left = int(rng.integers(0, max(1, width - self.patch_size + 1)))
            top = int(rng.integers(0, max(1, height - self.patch_size + 1)))
            clean_image = clean_image.crop((left, top, left + self.patch_size, top + self.patch_size))

        clean = np.asarray(clean_image, dtype=np.uint8)
        sigma = float(rng.uniform(*self.sigma_range))
        kernel_size = max(3, int(np.ceil(sigma * 4)) | 1)
        degraded = cv2.GaussianBlur(clean, (kernel_size, kernel_size), sigmaX=sigma)

        clean_tensor = torch.from_numpy(clean.transpose(2, 0, 1).copy()).float() / 255.0
        degraded_tensor = torch.from_numpy(degraded.transpose(2, 0, 1).copy()).float() / 255.0
        return degraded_tensor, clean_tensor
