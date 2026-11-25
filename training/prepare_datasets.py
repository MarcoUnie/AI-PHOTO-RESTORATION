"""Prepare and validate a dataset without downloading or transforming images remotely."""

import argparse
from pathlib import Path

from services.dataset_service import (
    discover_images,
    file_sha256,
    find_duplicate_hashes,
    split_paths,
    save_split_report,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--report", type=Path, default=Path("datasets/metadata/split.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    images = discover_images(args.dataset_dir)
    duplicates = find_duplicate_hashes(args.dataset_dir)
    hashes = {path: file_sha256(path) for path in images}
    split = split_paths(images, seed=args.seed, group_key=hashes.__getitem__)
    if images and len(split["train"]) != round(len(images) * 0.80):
        raise ValueError("Los duplicados impiden obtener una división exacta 80/20 sin fuga de datos")
    report = save_split_report(split, args.report)
    print(f"Imágenes encontradas: {len(images)}")
    print(f"Grupos duplicados: {len(duplicates)}")
    print(f"División reproducible guardada en: {report}")


if __name__ == "__main__":
    main()
