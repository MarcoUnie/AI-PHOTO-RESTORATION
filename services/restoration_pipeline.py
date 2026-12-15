"""Ordered, real image-restoration stages."""

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np
from PIL import Image

from models.restoration_models import RealESRGANRestorer

if TYPE_CHECKING:
    from models.inpainting_network import InpaintingUNet


PIPELINE_ORDER = ("restore", "inpaint", "colorize")


@dataclass(frozen=True)
class StageResult:
    name: str
    image: Image.Image
    changed: bool


class _DeblurStage:
    def __init__(self, model_dir: Path) -> None:
        self.restorer = RealESRGANRestorer(model_dir)

    def run(self, image: Image.Image) -> StageResult:
        restored = self.restorer.restore(image)
        changed = bool(np.any(np.asarray(restored) != np.asarray(image)))
        return StageResult("desenfoque", restored, changed)


class _DamageRepairStage:
    TILE_SIZE = 384
    TILE_CONTEXT = 64

    def __init__(self, checkpoint_path: Path) -> None:
        self.checkpoint_path = checkpoint_path
        self._model: InpaintingUNet | None = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from models.inpainting_network import InpaintingUNet
        except ImportError as exc:
            raise RuntimeError(
                "El checkpoint de inpainting requiere PyTorch; instala requirements-ai.txt"
            ) from exc

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if (
            not isinstance(checkpoint, dict)
            or not isinstance(checkpoint.get("base_channels"), int)
            or not isinstance(checkpoint.get("state_dict"), dict)
        ):
            raise ValueError(f"Checkpoint de inpainting inválido: {self.checkpoint_path}")
        model = InpaintingUNet(base_channels=checkpoint["base_channels"])
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        self._model = model

    def _repair_with_model(self, image: np.ndarray, mask: np.ndarray) -> Image.Image:
        self._load_model()
        model = self._model
        if model is None:
            raise RuntimeError(f"No se pudo cargar el checkpoint: {self.checkpoint_path}")
        import torch

        holes = mask > 0
        height, width = holes.shape
        tile, context = self.TILE_SIZE, self.TILE_CONTEXT
        repaired = image.copy()
        # Process the image in tiles with surrounding context so large (post-x4)
        # images do not exhaust memory; tiles without damage are skipped.
        for top in range(0, height, tile):
            for left in range(0, width, tile):
                bottom = min(height, top + tile)
                right = min(width, left + tile)
                core = holes[top:bottom, left:right]
                if not core.any():
                    continue
                y0, x0 = max(0, top - context), max(0, left - context)
                y1, x1 = min(height, bottom + context), min(width, right + context)
                rgb_tensor = torch.from_numpy(image[y0:y1, x0:x1].transpose(2, 0, 1).copy())
                rgb_tensor = rgb_tensor.unsqueeze(0).float() / 255.0
                mask_tensor = torch.from_numpy(holes[y0:y1, x0:x1].astype(np.float32))
                mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)
                with torch.inference_mode():
                    prediction = model(rgb_tensor, mask_tensor)[0]
                prediction_array = np.rint(
                    prediction.permute(1, 2, 0).numpy() * 255
                ).astype(np.uint8)
                predicted_core = prediction_array[
                    top - y0 : top - y0 + (bottom - top),
                    left - x0 : left - x0 + (right - left),
                ]
                target = repaired[top:bottom, left:right]
                target[core] = predicted_core[core]
        return Image.fromarray(repaired)

    def run(self, image: Image.Image) -> StageResult:
        rgb = np.asarray(image)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        local_mean = cv2.GaussianBlur(gray, (0, 0), 7)
        dark_damage = cv2.threshold(
            cv2.subtract(local_mean, gray),
            32,
            255,
            cv2.THRESH_BINARY,
        )[1]
        black_hat = cv2.morphologyEx(
            gray,
            cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)),
        )
        white_hat = cv2.morphologyEx(
            gray,
            cv2.MORPH_TOPHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)),
        )
        line_damage = cv2.threshold(
            cv2.add(black_hat, white_hat),
            45,
            255,
            cv2.THRESH_BINARY,
        )[1]
        mask = cv2.bitwise_or(dark_damage, line_damage)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        diagonal_lines = cv2.HoughLinesP(
            cv2.Canny(gray, 50, 150),
            1,
            np.pi / 180,
            threshold=max(40, min(rgb.shape[:2]) // 3),
            minLineLength=max(70, round(min(rgb.shape[:2]) * 0.45)),
            maxLineGap=12,
        )
        diagonal_mask = np.zeros(gray.shape, dtype=np.uint8)
        diagonal = 0
        if diagonal_lines is not None:
            lines = np.asarray(diagonal_lines).reshape(-1, 4)
            for line in lines:
                x1, y1, x2, y2 = map(int, line)
                length = float(np.hypot(x2 - x1, y2 - y1))
                if length < min(rgb.shape[:2]) * 0.45:
                    continue
                if min(x1, x2) <= 2 or max(x1, x2) >= gray.shape[1] - 2:
                    continue
                cv2.line(
                    diagonal_mask,
                    (x1, y1),
                    (x2, y2),
                    (255.0, 255.0, 255.0, 255.0),
                    6,
                )
                diagonal += 1
        if diagonal:
            mask = diagonal_mask
        damage_ratio = float(np.count_nonzero(mask)) / mask.size
        if damage_ratio < 0.0002 or damage_ratio > 0.18:
            return StageResult("reparación", image.copy(), False)
        if self.checkpoint_path.is_file():
            repaired_image = self._repair_with_model(rgb, mask)
            return StageResult(
                "reparación",
                repaired_image,
                bool(np.any(np.asarray(repaired_image) != rgb)),
            )
        repaired = cv2.inpaint(rgb, mask, 3, cv2.INPAINT_TELEA)
        return StageResult("reparación", Image.fromarray(repaired), True)


class _ColorizationStage:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir

    def run(self, image: Image.Image) -> StageResult:
        rgb = np.asarray(image.convert("RGB"))

        deploy = self.model_dir / "colorization_deploy_v1.prototxt"
        weights = self.model_dir / "colorization_release_v2.caffemodel"
        points = self.model_dir / "pts_in_hull.npy"
        missing = [path.name for path in (deploy, weights, points) if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Faltan pesos de colorización: " + ", ".join(missing)
            )

        net = cv2.dnn.readNetFromCaffe(str(deploy), str(weights))
        cluster = np.load(points).astype(np.float32)
        cluster = cluster.transpose().reshape(2, 313, 1, 1)
        net.getLayer(net.getLayerId("class8_ab")).blobs = [cluster]

        # The model works in float CIE Lab: L in [0, 100], input centred as L - 50.
        # (uint8 Lab from OpenCV scales L to [0, 255], which breaks both input and output.)
        lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        lightness = lab[:, :, 0]
        resized = cv2.resize(lightness, (224, 224), interpolation=cv2.INTER_AREA)
        net.setInput(cv2.dnn.blobFromImage(resized - 50.0))
        net.setInput(
            np.full((1, 313, 56, 56), 2.606, dtype=np.float32),
            "Trecip",
        )
        ab = net.forward("class8_ab")[0, :, :, :].transpose((1, 2, 0))
        ab = cv2.resize(
            ab, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC
        )
        output = np.dstack((lightness, ab)).astype(np.float32)
        output = cv2.cvtColor(output, cv2.COLOR_LAB2RGB)
        output = np.clip(output, 0.0, 1.0) * 255.0
        return StageResult(
            "colorización",
            Image.fromarray(output.round().astype(np.uint8)),
            True,
        )


class RestorationPipeline:
    def __init__(self, model_cache_dir: Path) -> None:
        self._stages = {
            "restore": _DeblurStage(model_cache_dir / "realesrgan"),
            "inpaint": _DamageRepairStage(
                model_cache_dir.parent / "finetuned" / "inpainting_unet.pth"
            ),
            "colorize": _ColorizationStage(model_cache_dir / "colorization"),
        }

    def run(
        self,
        image: Image.Image,
        tasks: list[str],
        progress_callback: Callable[[str, int], None] | None = None,
    ) -> tuple[Image.Image, list[StageResult]]:
        unknown = [task for task in tasks if task not in PIPELINE_ORDER]
        if unknown:
            raise ValueError(f"Tareas desconocidas: {', '.join(unknown)}")
        current = image.convert("RGB")
        results = []
        selected = [
            task
            for task in PIPELINE_ORDER
            if task in tasks and task != "colorize"
        ]
        needs_final_deblur = "inpaint" in tasks
        if needs_final_deblur:
            selected.append("restore")
        if "colorize" in tasks:
            selected.append("colorize")
        total_stages = len(selected)
        final_deblur_index = (
            len(selected) - 2 if "colorize" in tasks else len(selected) - 1
        )
        for index, task in enumerate(selected):
            if progress_callback is not None:
                progress_callback(task, max(1, round(index * 100 / total_stages)))
            result = self._stages[task].run(current)
            current = result.image
            if task == "restore" and index == final_deblur_index:
                result = StageResult("desenfoque final", result.image, result.changed)
            results.append(result)
            if progress_callback is not None:
                progress_callback(task, round((index + 1) * 100 / total_stages))
        return current, results
