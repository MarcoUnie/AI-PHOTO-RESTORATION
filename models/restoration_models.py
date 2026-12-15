"""Lazy adapters for pretrained restoration models."""

from pathlib import Path
import sys
import types

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as torchvision_functional


def _patch_basicsr_torchvision_compatibility() -> None:
    module_name = "torchvision.transforms.functional_tensor"
    if module_name not in sys.modules:
        compatibility_module = types.ModuleType(module_name)
        compatibility_module.rgb_to_grayscale = torchvision_functional.rgb_to_grayscale
        sys.modules[module_name] = compatibility_module


class RealESRGANRestorer:
    def __init__(self, model_dir: Path) -> None:
        self.model_path = model_dir / "RealESRGAN_x4plus.pth"
        self._restorer = None

    def restore(self, image: Image.Image) -> Image.Image:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Falta el modelo Real-ESRGAN: {self.model_path}")
        if self._restorer is None:
            _patch_basicsr_torchvision_compatibility()
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer

            network = RRDBNet(
                num_in_ch=3,
                num_out_ch=3,
                num_feat=64,
                num_block=23,
                num_grow_ch=32,
                scale=4,
            )
            self._restorer = RealESRGANer(
                scale=4,
                model_path=str(self.model_path),
                model=network,
                tile=128,
                tile_pad=10,
                pre_pad=10,
                half=False,
                device="cpu",
            )

        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        restored_bgr, _ = self._restorer.enhance(bgr, outscale=1)
        restored_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(restored_rgb)


class LaMaRestorer:
    MODEL_URL = (
        "https://github.com/enesmsahin/simple-lama-inpainting/"
        "releases/download/v0.1.0/big-lama.pt"
    )

    def __init__(self, model_dir: Path) -> None:
        self.model_path = model_dir / "lama" / "big-lama.pt"
        self._model = None

    def restore(self, image: Image.Image, mask: np.ndarray) -> Image.Image:
        if not self.model_path.is_file():
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(
                self.MODEL_URL,
                str(self.model_path),
                progress=True,
            )
        if self._model is None:
            self._model = torch.jit.load(
                str(self.model_path),
                map_location="cpu",
            )
            self._model.eval()

        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        mask_array = (mask > 0).astype(np.float32)
        height, width = rgb.shape[:2]
        padded_height = (height + 7) // 8 * 8
        padded_width = (width + 7) // 8 * 8
        padded_rgb = np.pad(
            rgb.transpose(2, 0, 1),
            ((0, 0), (0, padded_height - height), (0, padded_width - width)),
            mode="symmetric",
        )
        padded_mask = np.pad(
            mask_array[np.newaxis],
            ((0, 0), (0, padded_height - height), (0, padded_width - width)),
            mode="symmetric",
        )
        image_tensor = torch.from_numpy(padded_rgb).unsqueeze(0)
        mask_tensor = torch.from_numpy(padded_mask).unsqueeze(0)
        with torch.inference_mode():
            restored = self._model(image_tensor, mask_tensor)[0]
        restored_rgb = restored.permute(1, 2, 0).numpy()
        restored_rgb = np.clip(restored_rgb[:height, :width] * 255, 0, 255)
        return Image.fromarray(restored_rgb.astype(np.uint8))


class GFPGANRestorer:
    def __init__(self, model_dir: Path) -> None:
        self.model_path = model_dir / "gfpgan" / "GFPGANv1.4.pth"
        self._restorer = None

    def restore(self, image: Image.Image) -> Image.Image:
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Falta el modelo GFPGAN: {self.model_path}")
        if self._restorer is None:
            _patch_basicsr_torchvision_compatibility()
            from gfpgan import GFPGANer

            self._restorer = GFPGANer(
                model_path=str(self.model_path),
                upscale=1,
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=None,
                device="cpu",
            )

        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        _, _, restored_bgr = self._restorer.enhance(
            bgr,
            has_aligned=False,
            only_center_face=False,
            paste_back=True,
        )
        restored_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(restored_rgb)
