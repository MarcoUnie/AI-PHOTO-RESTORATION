from pathlib import Path

from PIL import Image

from services.dataset_service import (
    discover_images,
    find_duplicate_hashes,
    split_paths,
    split_train_test_paths,
)


def test_split_is_reproducible(tmp_path):
    paths = [tmp_path / f"{index}.jpg" for index in range(20)]
    first = split_paths(paths, seed=42)
    second = split_paths(paths, seed=42)
    assert first == second
    assert len(first["train"]) == 16
    assert len(first["test"]) == 4
    assert first["validation"] == []


def test_split_keeps_duplicate_groups_together(tmp_path):
    paths = [tmp_path / f"{index}.png" for index in range(20)]
    groups = {path: int(path.stem) // 2 for path in paths}

    split = split_train_test_paths(paths, seed=42, group_key=groups.__getitem__)

    assert len(split["train"]) == 16
    assert len(split["test"]) == 4
    assert {groups[path] for path in split["train"]}.isdisjoint(
        {groups[path] for path in split["test"]}
    )


def test_duplicate_detection(tmp_path):
    path_a = tmp_path / "a.png"
    path_b = tmp_path / "b.png"
    image = Image.new("RGB", (8, 8), "blue")
    image.save(path_a)
    image.save(path_b)

    duplicates = find_duplicate_hashes(tmp_path)

    assert len(duplicates) == 1
