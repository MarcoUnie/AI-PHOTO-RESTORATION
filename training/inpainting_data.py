"""Clean-image dataset with reproducible synthetic inpainting masks."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from services.dataset_service import discover_images, file_sha256


def _draw_scratch(mask: np.ndarray, rng: np.random.Generator) -> None:
    """Long, thin, almost straight line like a scratch on an old print."""
    height, width = mask.shape
    side = min(height, width)
    if rng.random() < 0.5:
        start = (int(rng.integers(width)), 0)
        end = (int(rng.integers(width)), height - 1)
    else:
        start = (0, int(rng.integers(height)))
        end = (width - 1, int(rng.integers(height)))
    if rng.random() < 0.4:
        # Partial scratch: keep only a random segment of the full line.
        t0, t1 = sorted(rng.uniform(0, 1, 2))
        start, end = (
            (
                int(start[0] + (end[0] - start[0]) * t0),
                int(start[1] + (end[1] - start[1]) * t0),
            ),
            (
                int(start[0] + (end[0] - start[0]) * max(t1, t0 + 0.3)),
                int(start[1] + (end[1] - start[1]) * max(t1, t0 + 0.3)),
            ),
        )
    segments = int(rng.integers(1, 4))
    jitter = side * 0.03
    points = [
        (
            int(start[0] + (end[0] - start[0]) * step / segments + rng.normal(0, jitter)),
            int(start[1] + (end[1] - start[1]) * step / segments + rng.normal(0, jitter)),
        )
        for step in range(segments + 1)
    ]
    thickness = max(1, int(round(rng.uniform(0.005, 0.035) * side)))
    for first, second in zip(points, points[1:]):
        cv2.line(mask, first, second, 1, thickness, cv2.LINE_8)


def _draw_stroke(mask: np.ndarray, rng: np.random.Generator) -> None:
    height, width = mask.shape
    point_count = int(rng.integers(2, 6))
    points = [
        (int(rng.integers(width)), int(rng.integers(height)))
        for _ in range(point_count)
    ]
    thickness = max(1, int(rng.uniform(0.02, 0.10) * min(height, width)))
    for start, end in zip(points, points[1:]):
        cv2.line(mask, start, end, 1, thickness, cv2.LINE_8)


def _draw_spots(mask: np.ndarray, rng: np.random.Generator) -> None:
    """Stains, holes and dust spots of irregular size."""
    height, width = mask.shape
    side = min(height, width)
    for _ in range(int(rng.integers(1, 8))):
        center = (int(rng.integers(width)), int(rng.integers(height)))
        if rng.random() < 0.6:
            radius = max(1, int(rng.uniform(0.005, 0.03) * side))
            axes = (radius, max(1, int(radius * rng.uniform(0.5, 1.5))))
        else:
            radius = max(2, int(rng.uniform(0.03, 0.12) * side))
            axes = (radius, max(2, int(radius * rng.uniform(0.4, 1.6))))
        cv2.ellipse(
            mask, center, axes, float(rng.uniform(0, 180)), 0, 360, 1, thickness=-1
        )


def _draw_rectangle(mask: np.ndarray, rng: np.random.Generator) -> None:
    height, width = mask.shape
    left = int(rng.integers(width))
    top = int(rng.integers(height))
    box_width = max(1, int(rng.uniform(0.05, 0.3) * width))
    box_height = max(1, int(rng.uniform(0.05, 0.3) * height))
    cv2.rectangle(
        mask,
        (left, top),
        (min(width - 1, left + box_width), min(height - 1, top + box_height)),
        1,
        thickness=-1,
    )


_MASK_SHAPES = (_draw_scratch, _draw_stroke, _draw_spots, _draw_rectangle)
_MASK_PROBABILITIES = (0.45, 0.25, 0.2, 0.1)


def generate_inpainting_mask(
    height: int,
    width: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if height < 1 or width < 1:
        raise ValueError("La máscara necesita dimensiones positivas")

    for _ in range(8):
        mask = np.zeros((height, width), dtype=np.uint8)
        for _ in range(int(rng.integers(1, 6))):
            shape = _MASK_SHAPES[int(rng.choice(len(_MASK_SHAPES), p=_MASK_PROBABILITIES))]
            shape(mask, rng)
        coverage = float(np.count_nonzero(mask)) / mask.size
        if 0.02 <= coverage <= 0.5:
            return mask

    fallback = np.zeros((height, width), dtype=np.uint8)
    box_width = max(1, width // 4)
    box_height = max(1, height // 4)
    left = max(0, (width - box_width) // 2)
    top = max(0, (height - box_height) // 2)
    fallback[top : top + box_height, left : left + box_width] = 1
    return fallback


def build_resized_cache(
    image_paths: list[Path],
    cache_dir: Path,
    max_side: int,
) -> list[Path]:
    """Store reduced copies so training does not decode full-size PNGs per sample."""
    if max_side < 16:
        raise ValueError("max_side debe ser como mínimo 16")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = []
    for path in sorted(Path(p) for p in image_paths):
        target = cache_dir / f"{file_sha256(path)[:16]}_{max_side}.png"
        if not target.is_file():
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
                image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                temporary = target.with_suffix(".tmp.png")
                image.save(temporary, compress_level=1)
                temporary.replace(target)
        cached.append(target)
    return cached


class InpaintingDataset(Dataset):
    def __init__(
        self,
        clean_dir: str | Path,
        patch_size: int = 128,
        seed: int = 42,
        image_paths: list[Path] | None = None,
        crops_per_image: int = 1,
        scale_range: tuple[float, float] = (1.0, 1.0),
        grayscale_probability: float = 0.0,
    ) -> None:
        self.clean_dir = Path(clean_dir)
        self.images = (
            sorted(Path(path) for path in image_paths)
            if image_paths is not None
            else discover_images(self.clean_dir)
        )
        if not self.images:
            raise FileNotFoundError(f"No hay imágenes limpias en {self.clean_dir}")
        if patch_size < 16:
            raise ValueError("patch_size debe ser como mínimo 16")
        if crops_per_image < 1:
            raise ValueError("crops_per_image debe ser positivo")
        low, high = scale_range
        if not 0 < low <= high:
            raise ValueError("scale_range debe cumplir 0 < mínimo <= máximo")
        if not 0 <= grayscale_probability <= 1:
            raise ValueError("grayscale_probability debe estar entre 0 y 1")
        self.patch_size = patch_size
        self.seed = int(seed)
        self.crops_per_image = int(crops_per_image)
        self.scale_range = (float(low), float(high))
        self.grayscale_probability = float(grayscale_probability)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch no puede ser negativo")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.images) * self.crops_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + index)
        with Image.open(self.images[index % len(self.images)]) as opened:
            clean_image = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = clean_image.size
        scale = float(rng.uniform(*self.scale_range))
        target_width = max(self.patch_size, int(round(width * scale)))
        target_height = max(self.patch_size, int(round(height * scale)))
        if (target_width, target_height) != (width, height):
            resample = (
                Image.Resampling.BICUBIC
                if target_width > width
                else Image.Resampling.LANCZOS
            )
            clean_image = clean_image.resize((target_width, target_height), resample)
            width, height = clean_image.size
        left = int(rng.integers(0, width - self.patch_size + 1))
        top = int(rng.integers(0, height - self.patch_size + 1))
        clean_image = clean_image.crop(
            (left, top, left + self.patch_size, top + self.patch_size)
        )

        clean = np.asarray(clean_image, dtype=np.uint8)
        if rng.random() < self.grayscale_probability:
            gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)
            clean = np.repeat(gray[:, :, None], 3, axis=2)
        if rng.random() < 0.5:
            clean = np.flip(clean, axis=1)
        if rng.random() < 0.5:
            clean = np.flip(clean, axis=0)
        if rng.random() < 0.5:
            clean = np.rot90(clean)
        clean = np.ascontiguousarray(clean)
        mask = generate_inpainting_mask(
            self.patch_size,
            self.patch_size,
            rng,
        )

        clean_tensor = torch.from_numpy(clean.transpose(2, 0, 1).copy()).float() / 255.0
        mask_tensor = torch.from_numpy(mask.copy()).unsqueeze(0).float()
        masked_tensor = clean_tensor * (1 - mask_tensor)
        return masked_tensor, mask_tensor, clean_tensor


class PairedInpaintingDataset(Dataset):
    def __init__(
        self,
        clean_dir: str | Path,
        damaged_dir: str | Path,
        patch_size: int = 128,
        seed: int = 42,
        image_paths: list[Path] | None = None,
        crops_per_image: int = 1,
    ) -> None:
        self.clean_dir = Path(clean_dir)
        self.damaged_dir = Path(damaged_dir)
        self.images = (
            sorted(Path(path) for path in image_paths)
            if image_paths is not None
            else discover_images(self.clean_dir)
        )
        if not self.images:
            raise FileNotFoundError(f"No hay imágenes limpias en {self.clean_dir}")
        if patch_size < 16:
            raise ValueError("patch_size debe ser al menos 16")
        if crops_per_image < 1:
            raise ValueError("crops-per-image debe ser positivo")
        self.patch_size = patch_size
        self.seed = seed
        self.crops_per_image = crops_per_image
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.images) * self.crops_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        clean_path = self.images[index % len(self.images)]
        damaged_name = clean_path.name.replace("_pristine.", "_damaged.")
        damaged_path = self.damaged_dir / damaged_name
        if not damaged_path.is_file():
            raise FileNotFoundError(f"Falta la imagen dañada: {damaged_path}")

        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + index)
        with Image.open(clean_path) as opened:
            clean_image = ImageOps.exif_transpose(opened).convert("RGB")
        with Image.open(damaged_path) as opened:
            damaged_image = ImageOps.exif_transpose(opened).convert("RGB")
        if clean_image.size != damaged_image.size:
            damaged_image = damaged_image.resize(
                clean_image.size,
                Image.Resampling.LANCZOS,
            )

        width, height = clean_image.size
        left = int(rng.integers(0, width - self.patch_size + 1))
        top = int(rng.integers(0, height - self.patch_size + 1))
        clean = np.asarray(
            clean_image.crop(
                (left, top, left + self.patch_size, top + self.patch_size)
            ),
            dtype=np.uint8,
        )
        damaged = np.asarray(
            damaged_image.crop(
                (left, top, left + self.patch_size, top + self.patch_size)
            ),
            dtype=np.uint8,
        )
        difference = cv2.cvtColor(cv2.absdiff(clean, damaged), cv2.COLOR_RGB2GRAY)
        mask = cv2.threshold(difference, 20, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
        )
        mask = (mask > 0).astype(np.float32)

        clean_tensor = torch.from_numpy(clean.transpose(2, 0, 1).copy()).float() / 255.0
        damaged_tensor = (
            torch.from_numpy(damaged.transpose(2, 0, 1).copy()).float() / 255.0
        )
        mask_tensor = torch.from_numpy(mask.copy()).unsqueeze(0)
        return damaged_tensor, mask_tensor, clean_tensor


class DamageDetectionDataset(Dataset):
    def __init__(
        self,
        clean_dir: str | Path,
        damaged_dir: str | Path,
        patch_size: int = 128,
        seed: int = 42,
        image_paths: list[Path] | None = None,
        crops_per_image: int = 1,
    ) -> None:
        self.clean_dir = Path(clean_dir)
        self.damaged_dir = Path(damaged_dir)
        self.images = (
            sorted(Path(path) for path in image_paths)
            if image_paths is not None
            else discover_images(self.clean_dir)
        )
        if not self.images:
            raise FileNotFoundError(f"No hay imágenes limpias en {self.clean_dir}")
        if patch_size < 16:
            raise ValueError("patch_size debe ser al menos 16")
        if crops_per_image < 1:
            raise ValueError("crops-per-image debe ser positivo")
        self.patch_size = patch_size
        self.seed = seed
        self.crops_per_image = crops_per_image
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.images) * self.crops_per_image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        clean_path = self.images[index % len(self.images)]
        damaged_path = self.damaged_dir / clean_path.name.replace(
            "_pristine.",
            "_damaged.",
        )
        if not damaged_path.is_file():
            raise FileNotFoundError(f"Falta la imagen dañada: {damaged_path}")

        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + index)
        with Image.open(clean_path) as opened:
            clean_image = ImageOps.exif_transpose(opened).convert("RGB")
        with Image.open(damaged_path) as opened:
            damaged_image = ImageOps.exif_transpose(opened).convert("RGB")
        if clean_image.size != damaged_image.size:
            damaged_image = damaged_image.resize(
                clean_image.size,
                Image.Resampling.LANCZOS,
            )

        width, height = clean_image.size
        left = int(rng.integers(0, width - self.patch_size + 1))
        top = int(rng.integers(0, height - self.patch_size + 1))
        clean = np.asarray(
            clean_image.crop(
                (left, top, left + self.patch_size, top + self.patch_size)
            ),
            dtype=np.uint8,
        )
        damaged = np.asarray(
            damaged_image.crop(
                (left, top, left + self.patch_size, top + self.patch_size)
            ),
            dtype=np.uint8,
        )
        difference = cv2.cvtColor(cv2.absdiff(clean, damaged), cv2.COLOR_RGB2GRAY)
        mask = cv2.threshold(difference, 18, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
        )
        mask = (mask > 0).astype(np.float32)

        damaged_tensor = (
            torch.from_numpy(damaged.transpose(2, 0, 1).copy()).float() / 255.0
        )
        mask_tensor = torch.from_numpy(mask.copy()).unsqueeze(0)
        return damaged_tensor, mask_tensor
