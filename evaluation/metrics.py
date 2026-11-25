"""Reference-based image metrics."""

import numpy as np
import cv2


def psnr(reference: np.ndarray, candidate: np.ndarray) -> float:
    if reference.shape != candidate.shape:
        raise ValueError("Las imágenes deben tener las mismas dimensiones")
    mse = np.mean((reference.astype(np.float64) - candidate.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")
    return float(20 * np.log10(255.0 / np.sqrt(mse)))


def ssim(reference: np.ndarray, candidate: np.ndarray) -> float:
    if reference.shape != candidate.shape or reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("SSIM requiere dos imágenes RGB de las mismas dimensiones")
    first = reference.astype(np.float64)
    second = candidate.astype(np.float64)
    mu_first = cv2.GaussianBlur(first, (11, 11), 1.5)
    mu_second = cv2.GaussianBlur(second, (11, 11), 1.5)
    variance_first = cv2.GaussianBlur(first * first, (11, 11), 1.5) - mu_first * mu_first
    variance_second = cv2.GaussianBlur(second * second, (11, 11), 1.5) - mu_second * mu_second
    covariance = cv2.GaussianBlur(first * second, (11, 11), 1.5) - mu_first * mu_second
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    score = ((2 * mu_first * mu_second + c1) * (2 * covariance + c2)) / (
        (mu_first**2 + mu_second**2 + c1) * (variance_first + variance_second + c2)
    )
    return float(np.mean(score))
