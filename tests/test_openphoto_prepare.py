import csv
import json

import pytest

pytest.importorskip("PIL")
from PIL import Image

from training.prepare_openphoto_dataset import prepare


def test_openphoto_preparation_creates_reproducible_80_20_split(tmp_path):
    rows = []
    for index in range(20):
        color = (index * 10 % 256, 20, 40)
        rows.append({
            "pristine_image": Image.new("RGB", (32, 32), color),
            "damaged_image": Image.new("RGB", (32, 32), (200, 100, 50)),
        })

    first = prepare(rows, tmp_path / "first", seed=42)
    second = prepare(rows, tmp_path / "second", seed=42)

    assert first["train_images"] == 16
    assert first["test_images"] == 4
    assert first["train_images"] == second["train_images"]

    manifest = list(csv.DictReader((tmp_path / "first" / "manifest.csv").open()))
    assert len(manifest) == 20
    assert {row["split"] for row in manifest} == {"train", "test"}

    summary = json.loads((tmp_path / "first" / "summary.json").read_text())
    assert summary["benchmark_status"].startswith("retained")


def test_openphoto_preparation_rejects_empty_rows(tmp_path):
    with pytest.raises(ValueError, match="no contiene filas"):
        prepare([], tmp_path)


def test_openphoto_preparation_consumes_row_generator_incrementally(tmp_path):
    rows = (
        {
            "pristine_image": Image.new("RGB", (16, 16), (index * 20, 0, 0)),
            "damaged_image": Image.new("RGB", (16, 16), (0, index * 20, 0)),
        }
        for index in range(4)
    )

    summary = prepare(rows, tmp_path / "streamed", total_rows=4)

    assert summary["train_images"] == 3
    assert summary["test_images"] == 1
