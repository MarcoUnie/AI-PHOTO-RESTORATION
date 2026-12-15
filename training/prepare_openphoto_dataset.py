"""Prepare OpenPhoto Restore images into a reproducible clean/train/test split."""

import argparse
import csv
import hashlib
import itertools
import json
import random
from collections.abc import Iterable, Iterator, Mapping, Sized
from itertools import islice
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_NAME = "joshuachin/openphoto-restore-dataset"


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _iter_dataset_rows(split: Iterable[Any]) -> Iterator[dict[str, Any]]:
    for row in split:
        if not isinstance(row, Mapping):
            raise ValueError("Cada fila del dataset debe ser un mapa de campos")
        yield {str(key): value for key, value in row.items()}


def prepare(
    rows: Iterable[dict[str, Any]],
    output_dir: Path,
    seed: int = 42,
    max_images: int = 0,
    total_rows: int | None = None,
) -> dict:
    if max_images < 0:
        raise ValueError("max-images no puede ser negativo")

    if total_rows is None:
        if not isinstance(rows, Sized):
            raise ValueError("total_rows es obligatorio para iterables sin longitud")
        total_rows = len(rows)
    if max_images:
        total_rows = min(total_rows, max_images)
    if total_rows < 2:
        raise ValueError("El dataset no contiene filas")

    split_indices = list(range(total_rows))
    random.Random(seed).shuffle(split_indices)
    train_indices = set(split_indices[: round(total_rows * 0.80)])

    split_dirs = {
        "train": output_dir / "train",
        "test": output_dir / "test",
    }
    for split_dir in split_dirs.values():
        split_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "manifest.csv"
    manifest_rows = []
    hashes: dict[str, set[str]] = {"train": set(), "test": set()}

    processed_rows = 0
    for source_index, row in enumerate(islice(rows, total_rows)):
        split_name = "train" if source_index in train_indices else "test"
        pristine = row["pristine_image"]
        damaged = row["damaged_image"]
        if not isinstance(pristine, Image.Image) or not isinstance(damaged, Image.Image):
            raise ValueError(
                "Las filas deben contener imágenes PIL en pristine_image y damaged_image"
            )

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
        processed_rows += 1

    if processed_rows != total_rows:
        raise ValueError(
            f"El iterable terminó antes de lo esperado: {processed_rows}/{total_rows} filas"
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
        "train_images": len(train_indices),
        "test_images": total_rows - len(train_indices),
        "train_ratio": len(train_indices) / total_rows,
        "test_ratio": (total_rows - len(train_indices)) / total_rows,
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
        from datasets import DatasetDict, load_dataset
    except ImportError as exc:
        raise SystemExit("Instale datasets y pyarrow para preparar este conjunto") from exc

    dataset = load_dataset(DATASET_NAME)
    if not isinstance(dataset, DatasetDict):
        raise ValueError("Se esperaba un DatasetDict no streaming de Hugging Face")
    source_train = dataset["train"]
    source_test = dataset["test"]
    if args.max_images:
        total_rows = min(args.max_images, len(source_train))
        rows = _iter_dataset_rows(islice(source_train, total_rows))
    else:
        total_rows = len(source_train) + len(source_test)
        rows = itertools.chain(
            _iter_dataset_rows(source_train),
            _iter_dataset_rows(source_test),
        )

    summary = prepare(
        rows,
        args.output_dir.resolve(),
        seed=args.seed,
        total_rows=total_rows,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
