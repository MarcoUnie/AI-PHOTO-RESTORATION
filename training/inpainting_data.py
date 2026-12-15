"""Clean-image dataset with reproducible synthetic inpainting masks."""

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from services.dataset_service import discover_images


def generate_inpainting_mask(
    height: int,
    width: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if height < 1 or width < 1:
        raise ValueError("La máscara necesita dimensiones positivas")

    for _ in range(8):
        mask = np.zeros((height, width), dtype=np.uint8)
        shape_count = int(rng.integers(1, 6))
        for _ in range(shape_count):
            if rng.random() < 0.65:
                point_count = int(rng.integers(2, 6))
                points = [
                    (
                        int(rng.integers(width)),
                        int(rng.integers(height)),
                    )
                    for _ in range(point_count)
                ]
                thickness = max(1, int(rng.uniform(0.02, 0.12) * min(height, width)))
                for start, end in zip(points, points[1:]):
                    cv2.line(
                        mask,
                        start,
                        end,
                        (1.0, 1.0, 1.0, 1.0),
                        thickness,
                        cv2.LINE_8,
                    )
            else:
                left = int(rng.integers(width))
                top = int(rng.integers(height))
                box_width = max(1, int(rng.uniform(0.1, 0.4) * width))
                box_height = max(1, int(rng.uniform(0.1, 0.4) * height))
                cv2.rectangle(
                    mask,
                    (left, top),
                    (
                        min(width - 1, left + box_width),
                        min(height - 1, top + box_height),
                    ),
                    (1.0, 1.0, 1.0, 1.0),
                    thickness=-1,
                )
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


class InpaintingDataset(Dataset):
    def __init__(
        self,
        clean_dir: str | Path,
        patch_size: int = 128,
        seed: int = 42,
        image_paths: list[Path] | None = None,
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
        self.patch_size = patch_size
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch no puede ser negativo")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
            left = int(rng.integers(0, width - self.patch_size + 1))
            top = int(rng.integers(0, height - self.patch_size + 1))
            clean_image = clean_image.crop(
                (left, top, left + self.patch_size, top + self.patch_size)
            )

        clean = np.asarray(clean_image, dtype=np.uint8)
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
