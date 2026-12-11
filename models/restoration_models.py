"""Lazy adapters for pretrained restoration models."""

from pathlib import Path
import sys
import types

import cv2
import numpy as np
from PIL import Image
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


class GFPGANRestorer:
    def __init__(self, model_dir: Path) -> None:
        self.model_path = model_dir / "GFPGANv1.4.pth"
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
        if restored_bgr is None:
            raise RuntimeError("GFPGAN no produjo una imagen restaurada")
        restored_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(restored_rgb)
