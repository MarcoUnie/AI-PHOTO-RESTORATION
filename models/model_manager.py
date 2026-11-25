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
            "deoldify": ModelInfo("deoldify", "DeOldify", "colorization", base / "deoldify", False,
                                  "https://github.com/jantic/DeOldify"),
            "codeformer": ModelInfo("codeformer", "CodeFormer", "face_restoration", base / "codeformer", False,
                                    "https://github.com/sczhou/CodeFormer"),
            "realesrgan": ModelInfo("realesrgan", "Real-ESRGAN", "super_resolution", base / "realesrgan", False,
                                    "https://github.com/xinntao/Real-ESRGAN"),
            "sd_inpainting": ModelInfo("sd_inpainting", "Stable Diffusion Inpainting", "inpainting",
                                       base / "sd-inpainting", False,
                                       "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting"),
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
