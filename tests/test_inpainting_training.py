import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from models.inpainting_network import InpaintingUNet
from models.damage_detector_network import DamageDetectorUNet
from training.inpainting_data import (
    InpaintingDataset,
    DamageDetectionDataset,
    PairedInpaintingDataset,
    build_resized_cache,
    generate_inpainting_mask,
)
from training.train_inpainting import (
    inpainting_loss,
    masked_l1_loss,
    resolve_device,
    split_train_validation,
    validate_source_split,
)
from training.train_damage_detector import detector_loss, detector_metrics


def test_synthetic_mask_is_binary_and_bounded():
    mask = generate_inpainting_mask(64, 64, np.random.default_rng(42))

    assert mask.shape == (64, 64)
    assert set(np.unique(mask)) <= {0, 1}
    assert 0.02 <= np.count_nonzero(mask) / mask.size <= 0.5


def test_inpainting_dataset_builds_masked_clean_pairs(tmp_path):
    images = tmp_path / "train" / "scene_class"
    images.mkdir(parents=True)
    Image.new("RGB", (32, 24), (80, 120, 160)).save(images / "scene.png")
    dataset = InpaintingDataset(tmp_path / "train", patch_size=16, seed=7)

    masked, mask, clean = dataset[0]

    assert masked.shape == (3, 16, 16)
    assert mask.shape == (1, 16, 16)
    assert clean.shape == (3, 16, 16)
    assert torch.all(masked[:, mask[0] == 1] == 0)
    assert torch.equal(masked[:, mask[0] == 0], clean[:, mask[0] == 0])


def test_paired_dataset_uses_real_damage_mask(tmp_path):
    clean_dir = tmp_path / "train"
    damaged_dir = tmp_path / "damaged" / "train"
    clean_dir.mkdir()
    damaged_dir.mkdir(parents=True)
    clean = np.full((64, 64, 3), 128, dtype=np.uint8)
    damaged = clean.copy()
    damaged[20:44, 20:44] = 255
    Image.fromarray(clean).save(clean_dir / "sample_pristine.png")
    Image.fromarray(damaged).save(damaged_dir / "sample_damaged.png")

    masked, mask, target = PairedInpaintingDataset(
        clean_dir,
        damaged_dir,
        patch_size=64,
        crops_per_image=1,
    )[0]

    assert masked.shape == (3, 64, 64)
    assert mask.shape == (1, 64, 64)
    assert torch.equal(masked[:, mask[0] == 0], target[:, mask[0] == 0])
    assert torch.count_nonzero(mask) > 100


def test_damage_detection_dataset_returns_image_and_mask(tmp_path):
    clean_dir = tmp_path / "train"
    damaged_dir = tmp_path / "damaged" / "train"
    clean_dir.mkdir()
    damaged_dir.mkdir(parents=True)
    clean = np.full((64, 64, 3), 128, dtype=np.uint8)
    damaged = clean.copy()
    damaged[20:44, 20:44] = 255
    Image.fromarray(clean).save(clean_dir / "scene_pristine.png")
    Image.fromarray(damaged).save(damaged_dir / "scene_damaged.png")

    damaged_tensor, mask = DamageDetectionDataset(
        clean_dir,
        damaged_dir,
        patch_size=64,
    )[0]

    assert damaged_tensor.shape == (3, 64, 64)
    assert mask.shape == (1, 64, 64)
    assert torch.count_nonzero(mask) > 100


def test_damage_detector_network_preserves_dimensions():
    model = DamageDetectorUNet(base_channels=4)
    image = torch.rand(2, 3, 17, 21)

    prediction = model(image)

    assert prediction.shape == (2, 1, 17, 21)
    assert 0 <= prediction.min() <= prediction.max() <= 1


def test_damage_detector_metrics_penalize_false_positives():
    target = torch.zeros(1, 1, 2, 2)
    target[:, :, 0, 0] = 1
    perfect = target.clone()
    false_positive = torch.ones_like(target)

    assert detector_metrics(perfect, target) == (1.0, 1.0, 1.0)
    assert detector_metrics(false_positive, target)[0] < 1.0
    assert detector_loss(perfect, target).item() < detector_loss(false_positive, target).item()


def test_inpainting_unet_preserves_odd_input_dimensions():
    model = InpaintingUNet(base_channels=4)
    image = torch.rand(2, 3, 17, 21)
    mask = torch.zeros(2, 1, 17, 21)
    mask[:, :, 4:12, 5:14] = 1

    prediction = model(image, mask)

    assert prediction.shape == image.shape
    assert 0 <= prediction.min() <= prediction.max() <= 1


def test_masked_loss_ignores_unmasked_pixels():
    clean = torch.zeros(1, 3, 2, 2)
    prediction = torch.zeros_like(clean)
    prediction[:, :, 1, 1] = 1
    mask = torch.zeros(1, 1, 2, 2)
    mask[:, :, 0, 0] = 1

    assert masked_l1_loss(prediction, clean, mask).item() == 0
    prediction[:, :, 0, 0] = 0.5
    assert masked_l1_loss(prediction, clean, mask).item() == pytest.approx(0.5)


def test_training_split_rejects_duplicate_images_across_train_and_test(tmp_path):
    train_dir = tmp_path / "train"
    test_dir = tmp_path / "test"
    train_dir.mkdir()
    test_dir.mkdir()
    image = Image.new("RGB", (16, 16), "navy")
    image.save(train_dir / "train.png")
    image.save(test_dir / "test.png")

    with pytest.raises(ValueError, match="idénticas entre train y test"):
        validate_source_split(tmp_path)


def test_train_validation_split_keeps_duplicate_files_together(tmp_path):
    paths = []
    groups = {}
    for index in range(4):
        image_path = tmp_path / f"scene_{index}.png"
        Image.new("RGB", (16, 16), (index * 40, 0, 0)).save(image_path)
        groups[f"hash-{index}"] = [image_path]
        paths.append(image_path)
    groups["hash-0"].append(tmp_path / "duplicate.png")

    train_files, validation_files = split_train_validation(groups, seed=42)

    assert train_files
    assert validation_files
    assert not (set(train_files) & set(validation_files))
    duplicate_group = set(groups["hash-0"])
    assert duplicate_group <= set(train_files) or duplicate_group <= set(validation_files)


def test_inpainting_loss_is_zero_for_perfect_fill_and_penalises_flat_fill():
    clean = torch.rand(2, 3, 32, 32)
    mask = torch.zeros(2, 1, 32, 32)
    mask[:, :, 8:24, 8:24] = 1

    assert inpainting_loss(clean.clone(), clean, mask).item() == pytest.approx(0, abs=1e-7)
    flat = torch.full_like(clean, float(clean.mean()))
    assert inpainting_loss(flat, clean, mask).item() > masked_l1_loss(flat, clean, mask).item()


def test_dataset_repeats_crops_and_applies_grayscale(tmp_path):
    images = tmp_path / "train"
    images.mkdir()
    Image.new("RGB", (64, 48), (200, 40, 10)).save(images / "scene.png")
    dataset = InpaintingDataset(
        images,
        patch_size=16,
        crops_per_image=3,
        scale_range=(0.5, 1.0),
        grayscale_probability=1.0,
    )

    assert len(dataset) == 3
    _, _, clean = dataset[2]
    assert torch.equal(clean[0], clean[1]) and torch.equal(clean[1], clean[2])


def test_resized_cache_limits_longest_side(tmp_path):
    source = tmp_path / "big.png"
    Image.new("RGB", (300, 120), "teal").save(source)

    cached = build_resized_cache([source], tmp_path / "cache", max_side=100)

    with Image.open(cached[0]) as image:
        assert max(image.size) == 100
    assert build_resized_cache([source], tmp_path / "cache", max_side=100) == cached


def test_masks_include_thin_scratches():
    rng = np.random.default_rng(3)
    thin = 0
    for _ in range(50):
        mask = generate_inpainting_mask(256, 256, rng)
        eroded = cv2.erode(mask, np.ones((7, 7), np.uint8))
        thin += int(np.count_nonzero(eroded) < 0.5 * np.count_nonzero(mask))
    assert thin > 5


def test_resolve_device_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("cuda")
    assert resolve_device("cpu").type == "cpu"
