"""Download and split the DIV2K HR dataset hosted on Hugging Face."""

import argparse
import csv
import hashlib
import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from PIL import Image, UnidentifiedImageError

from services.dataset_service import split_train_test_paths


HF_REPO_ID = "yangtao9009/DIV2K"
HF_REVISION = "2b92266eb811f7ef21cae17e2280beafd82c3c20"
ARCHIVE_NAME = "DIV2K_train.zip"
ARCHIVE_SIZE = 3_530_753_398
ARCHIVE_SHA256 = "7801b9a16c091fb47bf7ee9e0ec4fd80bae361f2a48994fdfa700b22d7343b2d"
MAX_DOWNLOAD_BYTES = 10_000_000_000
EXPECTED_IMAGES = 800


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(destination: Path, max_bytes: int = MAX_DOWNLOAD_BYTES) -> Path:
    if ARCHIVE_SIZE > max_bytes:
        raise ValueError(f"El archivo requiere {ARCHIVE_SIZE} bytes y supera el límite configurado")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != ARCHIVE_SIZE or sha256_file(destination) != ARCHIVE_SHA256:
            raise ValueError(f"El archivo existente no coincide con el dataset fijado: {destination}")
        return destination

    url = (
        f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/"
        f"{HF_REVISION}/{ARCHIVE_NAME}?download=true"
    )
    temporary = destination.with_suffix(destination.suffix + ".part")
    digest = hashlib.sha256()
    downloaded = 0
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) != ARCHIVE_SIZE:
                raise ValueError(f"Tamaño inesperado del archivo remoto: {content_length}")
            while chunk := response.read(8 * 1024 * 1024):
                downloaded += len(chunk)
                if downloaded > max_bytes or downloaded > ARCHIVE_SIZE:
                    raise ValueError("La descarga excedió el tamaño permitido")
                output.write(chunk)
                digest.update(chunk)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    if downloaded != ARCHIVE_SIZE or digest.hexdigest() != ARCHIVE_SHA256:
        temporary.unlink(missing_ok=True)
        raise ValueError("Tamaño o SHA-256 del archivo DIV2K no coincide con el repositorio fijado")
    temporary.replace(destination)
    return destination


def extract_hr_images(archive: Path, destination: Path, expected_count: int = EXPECTED_IMAGES) -> list[Path]:
    if destination.exists():
        existing = sorted(destination.glob("*.png"))
        if len(existing) == expected_count:
            return existing
        raise FileExistsError(f"El destino ya existe y no contiene {expected_count} PNG: {destination}")

    entries: list[tuple[zipfile.ZipInfo, str]] = []
    pattern = re.compile(r"DIV2K/(\d{4})\.png$")
    with zipfile.ZipFile(archive) as source:
        for info in source.infolist():
            path = PurePosixPath(info.filename)
            match = pattern.fullmatch(path.as_posix())
            if match:
                entries.append((info, match.group(1)))
        if len(entries) != expected_count:
            raise ValueError(f"Se esperaban {expected_count} imágenes HR, se encontraron {len(entries)}")

        destination.mkdir(parents=True)
        extracted: list[Path] = []
        try:
            for info, image_id in entries:
                output = destination / f"{image_id}.png"
                with source.open(info) as compressed, output.open("xb") as file:
                    shutil.copyfileobj(compressed, file)
                try:
                    with Image.open(output) as image:
                        image.verify()
                except (UnidentifiedImageError, OSError) as exc:
                    raise ValueError(f"Imagen dañada en el archivo: {info.filename}") from exc
                extracted.append(output)
        except Exception:
            for path in extracted:
                path.unlink(missing_ok=True)
            destination.rmdir()
            raise
    return sorted(extracted)


def prepare_split(
    images: list[Path],
    output_dir: Path,
    seed: int = 42,
) -> Path:
    if output_dir.exists():
        raise FileExistsError(f"El directorio de split ya existe: {output_dir}")
    hashes = {path: sha256_file(path) for path in images}
    split = split_train_test_paths(images, train_ratio=0.80, seed=seed, group_key=hashes.__getitem__)
    expected_train = round(len(images) * 0.80)
    if len(split["train"]) != expected_train:
        raise ValueError(
            "Los grupos duplicados impiden conseguir un split exacto 80/20; "
            "revise los grupos antes de continuar."
        )

    train_dir = output_dir / "train"
    test_dir = output_dir / "test"
    train_dir.mkdir(parents=True)
    test_dir.mkdir()
    manifest_path = output_dir / "split_manifest.csv"
    try:
        for name, members in split.items():
            target_dir = train_dir if name == "train" else test_dir
            for source in members:
                os.link(source, target_dir / source.name)
        with manifest_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["image_id", "sha256", "split", "source_path", "split_path"])
            for name in ("train", "test"):
                for source in split[name]:
                    target = (train_dir if name == "train" else test_dir) / source.name
                    writer.writerow([source.stem, hashes[source], name, str(source), str(target)])
        (output_dir / "train_meta_info.txt").write_text(
            "".join(f"train/{path.name}\n" for path in sorted(split["train"])),
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(output_dir)
        raise
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-download-gb", type=float, default=10.0)
    args = parser.parse_args()

    root = args.datasets_dir.resolve()
    raw_dir = root / "raw" / "div2k"
    archive_path = raw_dir / ARCHIVE_NAME
    images_dir = raw_dir / "DIV2K_train_HR"
    split_dir = root / "processed" / f"div2k-80-20-seed-{args.seed}"
    archive = download_archive(archive_path, int(args.max_download_gb * 1_000_000_000))
    images = extract_hr_images(archive, images_dir)
    manifest = prepare_split(images, split_dir, seed=args.seed)
    print(f"Imágenes totales: {len(images)}")
    print(f"Train: {len(list((split_dir / 'train').glob('*.png')))}")
    print(f"Test: {len(list((split_dir / 'test').glob('*.png')))}")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
