"""Registration and lifecycle management for optional AI models."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class RestorationModel(Protocol):
    name: str
    def load(self, device: str) -> None: ...
    def unload(self) -> None: ...


@dataclass(frozen=True)
class ModelInfo:
    key: str
    name: str
    task: str
    weights_dir: Path
    integrated: bool = False
    license_url: str = ""


class ModelManager:
    def __init__(self, model_cache_dir: Path) -> None:
        self.model_cache_dir = model_cache_dir
        self._models: dict[str, RestorationModel] = {}
        self._registered = self._build_registry()

    def _build_registry(self) -> dict[str, ModelInfo]:
        base = self.model_cache_dir
        return {
            "realesrgan": ModelInfo(
                "realesrgan",
                "Real-ESRGAN",
                "deblur",
                base / "realesrgan",
                (base / "realesrgan" / "RealESRGAN_x4plus.pth").is_file(),
                "https://github.com/xinntao/Real-ESRGAN",
            ),
            "gfpgan": ModelInfo(
                "gfpgan",
                "GFPGAN",
                "face_restoration",
                base / "gfpgan",
                (base / "gfpgan" / "GFPGANv1.4.pth").is_file(),
                "https://github.com/TencentARC/GFPGAN",
            ),
            "colorization": ModelInfo(
                "colorization",
                "Zhang et al.",
                "colorization",
                base / "colorization",
                all(
                    (base / "colorization" / filename).is_file()
                    for filename in (
                        "colorization_deploy_v1.prototxt",
                        "colorization_release_v2.caffemodel",
                        "pts_in_hull.npy",
                    )
                ),
                "https://github.com/richzhang/colorization",
            ),
            "inpaint": ModelInfo(
                "inpaint",
                "OpenCV Inpainting",
                "damage_repair",
                base / "inpaint",
                True,
                "https://docs.opencv.org/4.x/d7/d8b/tutorial_py_inpainting.html",
            ),
        }

    def list_models(self) -> list[ModelInfo]:
        return list(self._registered.values())

    def get_info(self, key: str) -> ModelInfo:
        return self._registered[key]

    def register_model(self, key: str, model: RestorationModel) -> None:
        self._models[key] = model

    def unload(self, key: str) -> None:
        model = self._models.pop(key, None)
        if model is not None:
            model.unload()

    def unload_all(self) -> None:
        for model in list(self._models.values()):
            model.unload()
        self._models.clear()
