"""Dataset discovery and split assignment without downloading data."""

from pathlib import Path
import hashlib
import csv
import random


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def discover_images(directory: str | Path) -> list[Path]:
    root = Path(directory)
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_duplicate_hashes(directory: str | Path) -> dict[str, list[Path]]:
    result: dict[str, list[Path]] = {}
    for path in discover_images(directory):
        digest = file_sha256(path)
        result.setdefault(digest, []).append(path)
    return {digest: paths for digest, paths in result.items() if len(paths) > 1}


def split_paths(
    paths: list[Path],
    train_ratio: float = 0.80,
    validation_ratio: float = 0.0,
    test_ratio: float = 0.20,
    seed: int = 42,
    group_key=None,
) -> dict[str, list[Path]]:
    if min(train_ratio, validation_ratio, test_ratio) < 0:
        raise ValueError("Los porcentajes no pueden ser negativos")
    if abs(train_ratio + validation_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Los porcentajes de división deben sumar 1.0")
    if group_key is None:
        shuffled = list(paths)
        random.Random(seed).shuffle(shuffled)
        train_end = round(len(shuffled) * train_ratio)
        validation_end = train_end + round(len(shuffled) * validation_ratio)
        return {
            "train": shuffled[:train_end],
            "validation": shuffled[train_end:validation_end],
            "test": shuffled[validation_end:],
        }

    groups: dict[object, list[Path]] = {}
    for path in paths:
        groups.setdefault(group_key(path), []).append(path)
    shuffled_groups = list(groups.values())
    random.Random(seed).shuffle(shuffled_groups)
    targets = {
        "train": round(len(paths) * train_ratio),
        "validation": round(len(paths) * validation_ratio),
    }
    split = {"train": [], "validation": [], "test": []}
    for group in shuffled_groups:
        candidates = [
            name for name in ("train", "validation")
            if targets[name] > len(split[name])
        ]
        if not candidates:
            split["test"].extend(group)
            continue
        closest = min(candidates, key=lambda name: abs(targets[name] - len(split[name]) - len(group)))
        split[closest].extend(group)
    return split


def split_train_test_paths(
    paths: list[Path],
    train_ratio: float = 0.80,
    seed: int = 42,
    group_key=None,
) -> dict[str, list[Path]]:
    """Split files into train and test without leaking grouped items."""
    split = split_paths(
        paths,
        train_ratio=train_ratio,
        validation_ratio=0.0,
        test_ratio=1.0 - train_ratio,
        seed=seed,
        group_key=group_key,
    )
    if not split["train"] or not split["test"]:
        raise ValueError("El split debe dejar imágenes en train y test")
    return {"train": split["train"], "test": split["test"]}


def save_split_report(split: dict[str, list[Path]], output: str | Path) -> Path:
    report = Path(output)
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "path"])
        for name in ("train", "validation", "test"):
            for path in split.get(name, []):
                writer.writerow([name, str(path)])
    return report
