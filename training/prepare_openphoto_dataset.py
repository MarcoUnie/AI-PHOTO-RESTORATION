"""Prepare OpenPhoto Restore images into a reproducible clean/train/test split."""

import argparse
import csv
import hashlib
import json
import random
from itertools import islice
from pathlib import Path

from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_NAME = "joshuachin/openphoto-restore-dataset"


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def prepare(rows, output_dir: Path, seed: int = 42, max_images: int = 0) -> dict:
    if max_images < 0:
        raise ValueError("max-images no puede ser negativo")

    selected = list(rows)
    if max_images:
        selected = selected[:max_images]
    if not selected:
        raise ValueError("El dataset no contiene filas")

    indexed = list(enumerate(selected))
    random.Random(seed).shuffle(indexed)
    train_count = round(len(indexed) * 0.80)
    train_items = indexed[:train_count]
    test_items = indexed[train_count:]

    split_dirs = {
        "train": output_dir / "train",
        "test": output_dir / "test",
    }
    for split_dir in split_dirs.values():
        split_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.csv"
    manifest_rows = []
    hashes: dict[str, set[str]] = {"train": set(), "test": set()}

    for split_name, items in (("train", train_items), ("test", test_items)):
        for source_index, row in items:
            pristine = row["pristine_image"]
            damaged = row["damaged_image"]
            if not isinstance(pristine, Image.Image) or not isinstance(damaged, Image.Image):
                raise ValueError("Las filas deben contener imágenes PIL en pristine_image y damaged_image")

            pristine = ImageOps.exif_transpose(pristine).convert("RGB")
            damaged = ImageOps.exif_transpose(damaged).convert("RGB")

            pristine_name = f"openphoto_{source_index:06d}_pristine.png"
            damaged_name = f"openphoto_{source_index:06d}_damaged.png"
            pristine_path = split_dirs[split_name] / pristine_name
            damaged_dir = output_dir / "damaged" / split_name
            damaged_dir.mkdir(parents=True, exist_ok=True)
            damaged_path = damaged_dir / damaged_name

            pristine.save(pristine_path, format="PNG", optimize=False)
            damaged.save(damaged_path, format="PNG", optimize=False)

            pristine_hash = sha256_bytes(pristine_path.read_bytes())
            damaged_hash = sha256_bytes(damaged_path.read_bytes())
            hashes[split_name].add(pristine_hash)
            manifest_rows.append(
                {
                    "split": split_name,
                    "source_index": source_index,
                    "pristine": str(pristine_path),
                    "damaged": str(damaged_path),
                    "pristine_sha256": pristine_hash,
                    "damaged_sha256": damaged_hash,
                }
            )

    if hashes["train"] & hashes["test"]:
        raise ValueError("Se detectó una fuga exacta entre train y test")

    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary = {
        "dataset": DATASET_NAME,
        "seed": seed,
        "train_images": len(train_items),
        "test_images": len(test_items),
        "train_ratio": 0.80,
        "test_ratio": 0.20,
        "manifest": str(manifest_path),
        "license": "CC BY 4.0 declarado por la ficha del dataset",
        "benchmark_status": "retained final test; do not use for model selection",
        "blur_usage": "Generate Gaussian blur from pristine_image only",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed" / "openphoto-80-20-seed-42")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-images", type=int, default=0, help="Límite para una ejecución piloto; 0 usa todo")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Instale datasets y pyarrow para preparar este conjunto") from exc

    dataset = load_dataset(DATASET_NAME, streaming=True)
    rows = []
    if args.max_images:
        rows.extend(islice(dataset["train"], args.max_images))
    else:
        rows.extend(dataset["train"])
        rows.extend(dataset["test"])

    summary = prepare(rows, args.output_dir.resolve(), seed=args.seed, max_images=0)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
