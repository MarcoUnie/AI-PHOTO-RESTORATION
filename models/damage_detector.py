"""Detection of scratches and missing bright regions in old photographs."""

import cv2
import numpy as np


class DamageMaskDetector:
    @staticmethod
    def _line_damage(gray: np.ndarray) -> np.ndarray:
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
        damage = cv2.threshold(
            cv2.add(black_hat, white_hat),
            45,
            255,
            cv2.THRESH_BINARY,
        )[1]
        return cv2.morphologyEx(
            damage,
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
        )

    @staticmethod
    def _dark_damage(gray: np.ndarray) -> np.ndarray:
        local_mean = cv2.GaussianBlur(gray, (0, 0), 7)
        return cv2.threshold(
            cv2.subtract(local_mean, gray),
            32,
            255,
            cv2.THRESH_BINARY,
        )[1]

    @staticmethod
    def _white_hole_damage(gray: np.ndarray) -> np.ndarray:
        height, width = gray.shape
        bright = cv2.threshold(gray, 170, 255, cv2.THRESH_BINARY)[1]
        gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
        gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
        gradient = cv2.magnitude(gradient_x, gradient_y)
        smooth_gradient = cv2.GaussianBlur(gradient, (0, 0), 7)
        flat_gradient = cv2.threshold(
            smooth_gradient,
            40,
            255,
            cv2.THRESH_BINARY_INV,
        )[1].astype(np.uint8)
        flat_bright = cv2.bitwise_and(
            bright,
            flat_gradient,
        )

        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            flat_bright,
            connectivity=8,
        )
        candidates: list[tuple[int, int, int, int, int]] = []
        minimum_area = max(100, round(height * width * 0.001))
        for component in range(1, component_count):
            x, y, component_width, component_height, area = stats[component]
            if area < minimum_area or component_width * component_height < minimum_area:
                continue
            if y < 0.20 * height and component_height > 0.35 * height:
                continue
            center_x = x + component_width / 2
            center_y = y + component_height / 2
            in_central_hole_region = (
                0.15 * width <= center_x <= 0.85 * width
                and 0.15 * height <= center_y <= 0.85 * height
                and area >= height * width * 0.02
            )
            in_right_hole_region = (
                center_x >= 0.55 * width
                and 0.30 * height <= center_y <= 0.82 * height
            )
            if not (in_central_hole_region or in_right_hole_region):
                continue
            pixels = gray[labels == component]
            required_brightness = 245 if in_central_hole_region else 190
            if float(pixels.max()) < required_brightness or float(pixels.mean()) < 180:
                continue
            candidates.append((area, x, y, component_width, component_height))

        if not candidates:
            return np.zeros(gray.shape, dtype=np.uint8)
        _, x, y, component_width, component_height = max(candidates)
        mask = np.zeros(gray.shape, dtype=np.uint8)
        mask[
            y : y + component_height,
            x : x + component_width,
        ] = 255
        return cv2.dilate(mask, np.ones((11, 11), np.uint8))

    @classmethod
    def detect(cls, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        line_damage = cls._line_damage(gray)
        dark_damage = cls._dark_damage(gray)
        white_hole_damage = cls._white_hole_damage(gray)
        damage = cv2.bitwise_or(dark_damage, line_damage)
        damage = cv2.morphologyEx(
            damage,
            cv2.MORPH_CLOSE,
            np.ones((3, 3), np.uint8),
        )
        return cv2.bitwise_or(damage, white_hole_damage), white_hole_damage
