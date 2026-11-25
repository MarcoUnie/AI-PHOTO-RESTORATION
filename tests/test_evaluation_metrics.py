import numpy as np
import pytest

from evaluation.metrics import psnr, ssim


def test_identical_images_have_perfect_reference_metrics():
    image = np.full((32, 32, 3), 127, dtype=np.uint8)

    assert psnr(image, image) == float("inf")
    assert ssim(image, image) == pytest.approx(1.0)


def test_metrics_reject_different_shapes():
    first = np.zeros((16, 16, 3), dtype=np.uint8)
    second = np.zeros((16, 15, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        psnr(first, second)
    with pytest.raises(ValueError):
        ssim(first, second)
