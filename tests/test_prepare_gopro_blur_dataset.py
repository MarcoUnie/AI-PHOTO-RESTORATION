import json

import pytest

pytest.importorskip("PIL")
from PIL import Image

from training.prepare_gopro_blur_dataset import prepare


def test_gopro_blur_preparation_creates_clean_80_20_split(tmp_path):
    rows = [{"image": Image.new("RGB", (64, 64), (index * 10 % 256, 40, 90))} for index in range(20)]

    first = prepare(rows, tmp_path / "first", seed=42)
    second = prepare(rows, tmp_path / "second", seed=42)

    assert first["train_images"] == 16
    assert first["test_images"] == 4
    assert first["train_images"] == second["train_images"]
    assert (tmp_path / "first" / "manifest.csv").exists()
    summary = json.loads((tmp_path / "first" / "summary.json").read_text())
    assert summary["dataset"] == "snah/GOPRO_Large"


def test_gopro_blur_preparation_rejects_empty_rows(tmp_path):
    with pytest.raises(ValueError, match="no contiene filas"):
        prepare([], tmp_path)
