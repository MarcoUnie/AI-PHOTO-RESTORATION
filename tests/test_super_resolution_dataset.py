import csv
import zipfile

from PIL import Image

from training.prepare_super_resolution_dataset import extract_hr_images, prepare_split


def test_extract_and_create_reproducible_80_20_split(tmp_path):
    archive = tmp_path / "small.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for index in range(10):
            image_path = tmp_path / f"{index:04d}.png"
            Image.new("RGB", (8, 8), (index * 10, 0, 0)).save(image_path)
            zipped.write(image_path, f"DIV2K/{index:04d}.png")

    images = extract_hr_images(archive, tmp_path / "raw", expected_count=10)
    manifest_path = prepare_split(images, tmp_path / "split", seed=42)

    with manifest_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert sum(row["split"] == "train" for row in rows) == 8
    assert sum(row["split"] == "test" for row in rows) == 2
    assert len({row["sha256"] for row in rows if row["split"] == "train"}.intersection(
        row["sha256"] for row in rows if row["split"] == "test"
    )) == 0
    assert len(list((tmp_path / "split" / "train").glob("*.png"))) == 8
    assert len(list((tmp_path / "split" / "test").glob("*.png"))) == 2
