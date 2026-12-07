"""Prepare a reproducible clean-image split from the Hugging Face GoPro_Large dataset."""

import argparse
import csv
import hashlib
import json
import random
from itertools import islice
from pathlib import Path

from PIL import Image, ImageOps


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_NAME = "snah/GOPRO_Large"


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def prepare(rows, output_dir: Path, seed: int = 42) -> dict:
    if not rows:
        raise ValueError("El dataset no contiene filas")

    indexed = list(enumerate(rows))
    random.Random(seed).shuffle(indexed)
    train_count = round(len(indexed) * 0.80)
    train_items = indexed[:train_count]
    test_items = indexed[train_count:]

    train_dir = output_dir / "train"
    test_dir = output_dir / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    hashes = {"train": set(), "test": set()}
    for split_name, items in (("train", train_items), ("test", test_items)):
        target_dir = train_dir if split_name == "train" else test_dir
        for source_index, row in items:
            if "image" not in row:
                raise ValueError("Cada fila debe contener el campo image")
            source_image = row["image"]
            if not isinstance(source_image, Image.Image):
                raise ValueError("El campo image debe ser una imagen PIL")
            image = ImageOps.exif_transpose(source_image).convert("RGB")
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            name = f"gopro_{source_index:06d}.png"
            target = target_dir / name
            image.save(target, format="PNG", optimize=False)
            digest = sha256_bytes(target.read_bytes())
            if digest in hashes[split_name]:
                raise ValueError("Se encontró un duplicado exacto dentro de una partición")
            hashes[split_name].add(digest)
            manifest_rows.append({
                "split": split_name,
                "source_index": source_index,
                "path": str(target),
                "sha256": digest,
                "width": image.width,
                "height": image.height,
            })

    if hashes["train"] & hashes["test"]:
        raise ValueError("Se detectó fuga exacta entre train y test")

    manifest = output_dir / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as file:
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
        "manifest": str(manifest),
        "license": "CC BY 4.0 declarado por la ficha del dataset espejo",
        "degradation": "Synthetic Gaussian blur during training/evaluation",
        "note": "GoPro frames are used as clean references; no unverified flat-frame pairing is assumed.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed" / "gopro-blur-seed-42")
    parser.add_argument("--limit", type=int, default=100, help="Número de filas del streaming a preparar")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.limit < 10:
        raise SystemExit("--limit debe ser al menos 10")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Instale datasets y pyarrow") from exc

    dataset = load_dataset(DATASET_NAME, split="train", streaming=True)
    rows = list(islice(dataset, args.limit))
    summary = prepare(rows, args.output_dir.resolve(), seed=args.seed)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
