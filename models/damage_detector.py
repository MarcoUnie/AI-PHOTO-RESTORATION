"""Detection of scratches and missing bright regions in old photographs."""

import cv2
import numpy as np


class DamageMaskDetector:
    @staticmethod
    def _line_damage(gray: np.ndarray) -> np.ndarray:
        response = np.zeros(gray.shape, dtype=np.uint8)
        center = 7
        for angle in (0, 45, 90, 135):
            radians = np.deg2rad(angle)
            offset_x = round(center * np.cos(radians))
            offset_y = round(center * np.sin(radians))
            kernel = np.zeros((15, 15), dtype=np.uint8)
            cv2.line(
                kernel,
                (center - offset_x, center - offset_y),
                (center + offset_x, center + offset_y),
                1,
                1,
            )
            for operation in (cv2.MORPH_BLACKHAT, cv2.MORPH_TOPHAT):
                feature = cv2.morphologyEx(gray, operation, kernel)
                response = cv2.max(response, feature)
        damage = cv2.threshold(
            response,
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
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            bright,
            connectivity=8,
        )
        holes = np.zeros(gray.shape, dtype=np.uint8)
        minimum_area = max(1, round(height * width * 0.000001))
        surrounding_kernel = np.ones((21, 21), np.uint8)
        for component in range(1, component_count):
            area = stats[component, cv2.CC_STAT_AREA]
            if area < minimum_area:
                continue
            component_mask = np.uint8(labels == component)
            pixels = gray[component_mask > 0]
            if float(pixels.max()) < 190 or float(pixels.mean()) < 180:
                continue
            surrounding = cv2.dilate(component_mask, surrounding_kernel) > 0
            surrounding &= gray <= 170
            if not np.any(surrounding):
                continue
            if float(pixels.mean()) - float(gray[surrounding].mean()) < 20:
                continue
            holes[component_mask > 0] = 255
        return cv2.dilate(holes, np.ones((11, 11), np.uint8))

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
