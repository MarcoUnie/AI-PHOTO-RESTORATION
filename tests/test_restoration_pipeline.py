import numpy as np
import pytest

torch = pytest.importorskip("torch")

from models.restoration_network import RestorationCNN
from training.restoration_data import (
    GaussianBlurDataset,
    RestorationDataset,
    add_synthetic_scratches,
    apply_degradation,
)
from training.train_restoration import restoration_loss, validate_source_split


@pytest.mark.parametrize(
    ("kind", "severity"),
    [
        ("gaussian_noise", 20),
        ("gaussian_blur", 1.2),
        ("jpeg", 30),
        ("low_resolution", 4),
        ("scratches", 3),
    ],
)
def test_degradation_preserves_dimensions_and_rgb(kind, severity):
    clean = np.random.default_rng(1).integers(0, 256, (40, 48, 3), dtype=np.uint8)

    degraded = apply_degradation(clean, kind, np.random.default_rng(2), severity)

    assert degraded.shape == clean.shape
    assert degraded.dtype == np.uint8
    assert not np.array_equal(degraded, clean)


def test_training_dataset_returns_aligned_clean_and_degraded_pairs(tmp_path):
    from PIL import Image

    image = np.random.default_rng(3).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    Image.fromarray(image).save(tmp_path / "clean.png")
    dataset = RestorationDataset(tmp_path, patch_size=32)

    degraded, clean, scratch_mask = dataset[0]

    assert degraded.shape == clean.shape == (3, 32, 32)
    assert scratch_mask.shape == (32, 32)
    assert torch.isfinite(degraded).all()
    assert torch.isfinite(clean).all()


def test_gaussian_blur_dataset_returns_aligned_pair(tmp_path):
    from PIL import Image

    clean = np.random.default_rng(5).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    Image.fromarray(clean).save(tmp_path / "clean.png")
    dataset = GaussianBlurDataset(tmp_path, patch_size=32, seed=42)

    degraded, reference = dataset[0]

    assert degraded.shape == reference.shape == (3, 32, 32)
    assert torch.isfinite(degraded).all()
    assert torch.isfinite(reference).all()


def test_scratch_generator_marks_corrupted_pixels():
    clean = np.full((32, 32, 3), 127, dtype=np.uint8)

    degraded, mask = add_synthetic_scratches(clean, np.random.default_rng(4), count=2)

    assert mask.shape == (32, 32)
    assert 0.9 < mask.max() <= 1
    assert np.count_nonzero(mask) > 0
    assert np.any(degraded != clean)


def test_restoration_network_starts_as_identity_and_preserves_shape():
    model = RestorationCNN(channels=8, blocks=1)
    inputs = torch.rand(1, 3, 32, 32)

    outputs = model(inputs)

    assert outputs.shape == inputs.shape
    assert torch.equal(outputs, inputs)


def test_scratch_weighting_keeps_constant_error_scale():
    clean = torch.zeros(1, 3, 8, 8)
    restored = torch.full_like(clean, 0.2)
    scratch_mask = torch.zeros(1, 1, 8, 8)
    scratch_mask[:, :, 3, :] = 1

    loss = restoration_loss(restored, clean, scratch_mask, scratch_loss_weight=5)

    assert loss.item() == pytest.approx(0.2)


def test_source_split_rejects_identical_images_with_different_names(tmp_path):
    from PIL import Image

    train_dir = tmp_path / "train"
    test_dir = tmp_path / "test"
    train_dir.mkdir()
    test_dir.mkdir()
    training_images = zip(
        ("train.png", "second.png", "third.png", "fourth.png"),
        ("white", "red", "blue", "black"),
    )
    for name, color in training_images:
        Image.new("RGB", (16, 16), color).save(train_dir / name)
    Image.new("RGB", (16, 16), "white").save(test_dir / "test.png")

    with pytest.raises(ValueError, match="idénticas"):
        validate_source_split(tmp_path)
