"""Fetch pinned official Real-ESRGAN source and fine-tuning checkpoints."""

import argparse
import hashlib
import subprocess
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_COMMIT = "a4abfb2979a7bbff3f69f58f58ae324608821e27"
ASSETS = {
    "RealESRNet_x4plus.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
        67_040_989,
        "a820b9bde89a874d7599d545567308ce6c128fc8754a53208eda016d40aa81df",
    ),
    "RealESRGAN_x4plus_netD.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.3/RealESRGAN_x4plus_netD.pth",
        17_587_089,
        "afc291719bf0a8bd25ba2b4afbbc5fc0634382dac111d3e1d3a7240d32dfd33a",
    ),
}


def download_asset(url: str, destination: Path, expected_size: int, expected_sha256: str) -> None:
    if destination.exists():
        if destination.stat().st_size != expected_size or sha256_file(destination) != expected_sha256:
            raise ValueError(f"El checkpoint existente no coincide con el asset fijado: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    written = 0
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                written += len(chunk)
                if written > expected_size:
                    raise ValueError(f"El checkpoint excede el tamaño esperado: {destination.name}")
                output.write(chunk)
                digest.update(chunk)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    if written != expected_size or digest.hexdigest() != expected_sha256:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Tamaño o SHA-256 inesperado para el checkpoint {destination.name}")
    temporary.replace(destination)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_source(destination: Path) -> None:
    if destination.exists():
        commit = subprocess.run(
            ["git", "-C", str(destination), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if commit != UPSTREAM_COMMIT:
            raise ValueError(f"Ya existe una copia de Real-ESRGAN en otro commit: {commit}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--no-checkout", "https://github.com/xinntao/Real-ESRGAN.git", str(destination)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(destination), "checkout", "--detach", UPSTREAM_COMMIT],
            check=True,
        )
    patch = PROJECT_ROOT / "training" / "patches" / "realesrgan-cpu.patch"
    check = subprocess.run(
        ["git", "-C", str(destination), "apply", "--check", str(patch)],
        capture_output=True,
        text=True,
    )
    if check.returncode == 0:
        subprocess.run(["git", "-C", str(destination), "apply", str(patch)], check=True)
        return
    reverse_check = subprocess.run(
        ["git", "-C", str(destination), "apply", "--reverse", "--check", str(patch)],
        capture_output=True,
        text=True,
    )
    if reverse_check.returncode != 0:
        raise RuntimeError(f"No se pudo aplicar el parche CPU de forma segura: {check.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "models" / "pretrained")
    args = parser.parse_args()

    ensure_source(args.models_dir / "realesrgan-source")
    for name, (url, size, sha256) in ASSETS.items():
        download_asset(url, args.models_dir / name, size, sha256)
    print(f"Fuente y checkpoints oficiales descargados en {args.models_dir}")


if __name__ == "__main__":
    main()
