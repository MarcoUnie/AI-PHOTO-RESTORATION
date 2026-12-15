import numpy as np
import pytest
import torch
from PIL import Image

from models.inpainting_network import InpaintingUNet
from training.inpainting_data import InpaintingDataset, generate_inpainting_mask
from training.train_inpainting import (
    masked_l1_loss,
    split_train_validation,
    validate_source_split,
)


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
