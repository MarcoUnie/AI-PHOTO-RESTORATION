"""Detect the photograph contained in an imported image."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ImageAnalysis:
    image: Image.Image
    region: tuple[int, int, int, int]
    cropped: bool
    confidence: float


class ImageAnalyzer:
    """Find a photo surrounded by a uniform scan/background."""

    @staticmethod
    def analyze(image: Image.Image) -> ImageAnalysis:
        if image.width < 16 or image.height < 16:
            return ImageAnalysis(image.copy(), (0, 0, image.width, image.height), False, 1.0)

        rgb = np.asarray(image.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        border = np.concatenate(
            (
                gray[: max(1, gray.shape[0] // 20), :].reshape(-1),
                gray[-max(1, gray.shape[0] // 20) :, :].reshape(-1),
                gray[:, : max(1, gray.shape[1] // 20)].reshape(-1),
                gray[:, -max(1, gray.shape[1] // 20) :].reshape(-1),
            )
        )
        background = float(np.median(border))
        difference = cv2.absdiff(gray, np.full(gray.shape, round(background), dtype=np.uint8))
        _, mask = cv2.threshold(difference, 18, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return ImageAnalysis(image.copy(), (0, 0, image.width, image.height), False, 1.0)

        x, y, width, height = cv2.boundingRect(max(contours, key=cv2.contourArea))
        image_area = image.width * image.height
        region_area = width * height
        confidence = region_area / image_area
        margin = max(2, round(min(image.width, image.height) * 0.01))
        is_photo_region = (
            confidence >= 0.20
            and confidence < 0.98
            and width >= image.width * 0.25
            and height >= image.height * 0.25
            and (
                x > margin
                or y > margin
                or x + width < image.width - margin
                or y + height < image.height - margin
            )
        )
        if not is_photo_region:
            return ImageAnalysis(image.copy(), (0, 0, image.width, image.height), False, confidence)

        region = (x, y, width, height)
        cropped = image.crop((x, y, x + width, y + height))
        return ImageAnalysis(cropped, region, True, confidence)
