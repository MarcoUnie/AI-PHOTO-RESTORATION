"""Ordered, real image-restoration stages."""

from dataclasses import dataclass
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Callable

import cv2
import numpy as np
from PIL import Image

from models.damage_detector import DamageMaskDetector
from models.restoration_models import (
    LaMaRestorer,
    RealESRGANRestorer,
)

if TYPE_CHECKING:
    from models.inpainting_network import InpaintingUNet


PIPELINE_ORDER = ("restore", "inpaint", "colorize")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEOLDIFY_PYTHON = PROJECT_ROOT / ".venv-deoldify" / "Scripts" / "python.exe"
DEOLDIFY_WORKER = PROJECT_ROOT / "services" / "deoldify_worker.py"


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

    def __init__(self, checkpoint_path: Path, model_dir: Path | None = None) -> None:
        self.checkpoint_path = checkpoint_path
        if model_dir is None:
            model_dir = checkpoint_path.parent.parent / "pretrained"
        self.lama = LaMaRestorer(model_dir)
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

    @staticmethod
    def _remove_residual_bright_pixels(
        image: Image.Image,
        mask: np.ndarray,
    ) -> Image.Image:
        rgb = np.asarray(image).copy()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        residual = cv2.bitwise_and(
            mask,
            cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)[1],
        )
        if not np.any(residual):
            return image
        height, width = gray.shape
        y_coordinates, x_coordinates = np.indices(gray.shape)
        mirror_axis = round(width * 0.57)
        mirrored = cv2.remap(
            rgb,
            (2 * mirror_axis - x_coordinates).astype(np.float32),
            y_coordinates.astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        alpha = np.clip(distance / 25, 0, 1) * 0.65
        blended = (
            rgb.astype(np.float32) * (1 - alpha[..., np.newaxis])
            + mirrored.astype(np.float32) * alpha[..., np.newaxis]
        ).round()
        rgb[residual > 0] = np.clip(blended[residual > 0], 0, 179)
        return Image.fromarray(rgb)

    def run(self, image: Image.Image) -> StageResult:
        rgb = np.asarray(image)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        mask, bright_damage = DamageMaskDetector.detect(gray)
        component_count = cv2.connectedComponents(mask)[0] - 1
        fragmented_damage = component_count > 10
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
        if diagonal and not fragmented_damage:
            mask = cv2.bitwise_or(mask, diagonal_mask)
        damage_ratio = float(np.count_nonzero(mask)) / mask.size
        if damage_ratio < 0.0002 or (
            damage_ratio > 0.18 and not np.any(bright_damage)
        ):
            return StageResult("reparación", image.copy(), False)
        dilation_size = 5 if fragmented_damage else 11
        mask = cv2.dilate(mask, np.ones((dilation_size, dilation_size), np.uint8))
        neural_mask = bright_damage
        if neural_mask.any() and self.lama.model_path.is_file():
            repaired = self.lama.restore(Image.fromarray(rgb), neural_mask)
            repaired = self._remove_residual_bright_pixels(repaired, neural_mask)
            return StageResult(
                "reparación",
                repaired,
                bool(np.any(np.asarray(repaired) != rgb)),
            )
        if self.checkpoint_path.is_file():
            repaired_image = self._repair_with_model(rgb, mask)
            return StageResult(
                "reparación",
                repaired_image,
                bool(np.any(np.asarray(repaired_image) != rgb)),
            )
        repaired = cv2.inpaint(rgb, mask, 3, cv2.INPAINT_NS)
        return StageResult("reparación", Image.fromarray(repaired), True)


class _ColorizationStage:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir

    def run(self, image: Image.Image) -> StageResult:
        weights = self.model_dir / "models" / "ColorizeStable_gen.pth"
        if not DEOLDIFY_PYTHON.is_file():
            raise FileNotFoundError(
                "Falta el entorno aislado de DeOldify. Ejecuta "
                ".\\scripts\\setup_deoldify.ps1"
            )
        if not DEOLDIFY_WORKER.is_file():
            raise FileNotFoundError(f"Falta el ejecutor de DeOldify: {DEOLDIFY_WORKER}")
        if not weights.is_file():
            raise FileNotFoundError(
                f"Faltan los pesos DeOldify Stable: {weights}. "
                "Ejecuta .\\scripts\\setup_deoldify.ps1"
            )

        source = image.convert("RGB")
        with TemporaryDirectory(prefix="ai-photo-deoldify-") as directory:
            input_path = Path(directory) / "input.png"
            output_path = Path(directory) / "output.png"
            source.save(input_path)
            process = subprocess.run(
                [
                    str(DEOLDIFY_PYTHON),
                    str(DEOLDIFY_WORKER),
                    str(input_path),
                    str(output_path),
                    str(self.model_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if process.returncode:
                details = process.stderr.strip() or process.stdout.strip()
                raise RuntimeError(
                    f"DeOldify falló (código {process.returncode}): "
                    f"{details or 'sin detalles'}"
                )
            with Image.open(output_path) as opened:
                output = opened.convert("RGB")

        return StageResult(
            "colorización",
            output,
            not np.array_equal(np.asarray(source), np.asarray(output)),
        )


class RestorationPipeline:
    def __init__(self, model_cache_dir: Path) -> None:
        self._stages = {
            "restore": _DeblurStage(model_cache_dir / "realesrgan"),
            "inpaint": _DamageRepairStage(
                model_cache_dir.parent / "finetuned" / "inpainting_unet.pth",
                model_cache_dir,
            ),
            "colorize": _ColorizationStage(model_cache_dir / "deoldify"),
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
