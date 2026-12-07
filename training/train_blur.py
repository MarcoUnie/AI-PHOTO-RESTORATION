"""Train a compact CNN specifically to restore Gaussian-blurred images."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.restoration_network import RestorationCNN
from services.dataset_service import file_sha256, split_train_test_paths
from training.restoration_data import GaussianBlurDataset, IMAGE_EXTENSIONS


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def validate_clean_split(dataset_dir: Path) -> tuple[list[Path], list[Path], list[Path]]:
    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError("Se requieren directorios train/ y test/ con imágenes limpias")
    train_files = sorted(path for path in train_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    test_files = sorted(path for path in test_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not train_files or not test_files:
        raise ValueError("Train y test deben contener al menos una imagen")

    train_hashes = {file_sha256(path) for path in train_files}
    test_hashes = {file_sha256(path) for path in test_files}
    if train_hashes & test_hashes:
        raise ValueError("Se detectaron imágenes idénticas entre train y test")

    return train_files, test_files, []


def split_train_validation(train_files: list[Path], seed: int) -> tuple[list[Path], list[Path]]:
    if len(train_files) < 2:
        raise ValueError("Se necesitan al menos 2 imágenes de train para crear validación")
    hashes = {path: file_sha256(path) for path in train_files}
    split = split_train_test_paths(train_files, train_ratio=0.90, seed=seed, group_key=hashes.__getitem__)
    if not split["train"] or not split["test"]:
        raise ValueError("No fue posible crear particiones train y validation")
    return split["train"], split["test"]


def make_optimizer(name: str, model: torch.nn.Module, learning_rate: float) -> torch.optim.Optimizer:
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=learning_rate)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    raise ValueError("Optimizador no admitido")


def save_history(output_path: Path, history: list[dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = output_path.with_name(output_path.stem + "_history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    csv_path = output_path.with_name(output_path.stem + "_history.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "train_loss", "validation_loss", "validation_psnr", "validation_ssim"])
        writer.writeheader()
        writer.writerows(history)


def train(args: argparse.Namespace) -> dict:
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs y batch-size deben ser positivos")
    if args.learning_rate <= 0:
        raise ValueError("learning-rate debe ser positivo")
    if args.patch_size < 16:
        raise ValueError("patch-size debe ser al menos 16")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Se solicitó CUDA, pero no hay GPU disponible")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cuda" if args.device == "cuda" else "cpu")
    device = torch.device(device_name)

    train_files, test_files, _ = validate_clean_split(args.dataset_dir.resolve())
    validation_train_files, validation_files = split_train_validation(train_files, args.seed)

    train_dataset = GaussianBlurDataset(args.dataset_dir / "train", patch_size=args.patch_size, sigma_range=(args.sigma_min, args.sigma_max), seed=args.seed, image_paths=validation_train_files)
    validation_dataset = GaussianBlurDataset(args.dataset_dir / "train", patch_size=args.patch_size, sigma_range=(args.sigma_min, args.sigma_max), seed=args.seed + 1, image_paths=validation_files)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    validation_loader = DataLoader(validation_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = RestorationCNN(channels=args.channels, blocks=args.blocks).to(device)
    optimizer = make_optimizer(args.optimizer, model, args.learning_rate)
    start_epoch = 0
    best_validation_loss = float("inf")

    if args.resume:
        checkpoint = torch.load(args.resume.resolve(), map_location="cpu", weights_only=True)
        if (int(checkpoint["channels"]), int(checkpoint["blocks"])) != (args.channels, args.blocks):
            raise ValueError("El checkpoint no coincide con la arquitectura solicitada")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model = model.to(device)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint.get("epoch", 0))
        best_validation_loss = float(checkpoint.get("best_validation_loss", "inf"))

    history = []
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch + 1, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        batches = 0
        for degraded, clean in train_loader:
            degraded = degraded.to(device)
            clean = clean.to(device)
            optimizer.zero_grad(set_to_none=True)
            restored = model(degraded)
            loss = torch.mean(torch.abs(restored - clean))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            batches += 1
        train_loss = total_loss / max(1, batches)

        validation_dataset.set_epoch(epoch)
        model.eval()
        validation_loss = 0.0
        validation_batches = 0
        with torch.inference_mode():
            for degraded, clean in validation_loader:
                degraded = degraded.to(device)
                clean = clean.to(device)
                restored = model(degraded)
                validation_loss += float(torch.mean(torch.abs(restored - clean)).cpu())
                validation_batches += 1
        validation_loss /= max(1, validation_batches)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_psnr": "",
            "validation_ssim": "",
        }
        history.append(row)

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save({
                "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "channels": args.channels,
                "blocks": args.blocks,
                "seed": args.seed,
                "patch_size": args.patch_size,
                "sigma_range": [args.sigma_min, args.sigma_max],
                "optimizer": args.optimizer,
                "learning_rate": args.learning_rate,
                "best_validation_loss": best_validation_loss,
                "initialized_from": str(args.resume.resolve()) if args.resume else None,
                "test_images_available": len(test_files),
                "test_used_for_selection": False,
            }, output_path)

        print(f"Época {epoch}/{args.epochs} - train L1={train_loss:.6f} - val L1={validation_loss:.6f}", flush=True)

    save_history(output_path, history)
    result = {
        "output": str(output_path),
        "epochs": args.epochs,
        "train_images": len(validation_train_files),
        "validation_images": len(validation_files),
        "test_images": len(test_files),
        "test_used_for_selection": False,
        "best_validation_loss": best_validation_loss,
        "history": str(output_path.with_name(output_path.stem + "_history.json")),
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed" / "openphoto-pilot-seed-42")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "finetuned" / "openphoto_blur_seed42.pth")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--optimizer", choices=("adam", "adamw", "sgd"), default="adam")
    parser.add_argument("--sigma-min", type=float, default=0.8)
    parser.add_argument("--sigma-max", type=float, default=1.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    try:
        train(args)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
