"""Train an inpainting U-Net from clean images and synthetic masks."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.inpainting_network import InpaintingUNet
from services.dataset_service import discover_images, file_sha256
from training.inpainting_data import InpaintingDataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def validate_source_split(
    dataset_root: Path,
) -> tuple[list[Path], list[Path], dict[str, list[Path]]]:
    train_files = discover_images(dataset_root / "train")
    test_files = discover_images(dataset_root / "test")
    if not train_files or not test_files:
        raise FileNotFoundError(
            f"Se esperan imágenes limpias en {dataset_root}\\train y {dataset_root}\\test"
        )

    train_groups: dict[str, list[Path]] = {}
    for path in train_files:
        train_groups.setdefault(file_sha256(path), []).append(path)
    test_hashes = {file_sha256(path) for path in test_files}
    if train_groups.keys() & test_hashes:
        raise ValueError("Hay imágenes idénticas entre train y test")
    if len(train_groups) < 2:
        raise ValueError("Se necesitan al menos dos imágenes limpias distintas en train")
    return train_files, test_files, train_groups


def split_train_validation(
    groups: dict[str, list[Path]],
    seed: int,
) -> tuple[list[Path], list[Path]]:
    if len(groups) < 2:
        raise ValueError("Se necesitan al menos dos grupos de imágenes para validar")
    shuffled = list(groups.values())
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * 0.1))
    validation_count = min(validation_count, len(shuffled) - 1)
    validation_files = [
        path for group in shuffled[:validation_count] for path in group
    ]
    train_files = [
        path for group in shuffled[validation_count:] for path in group
    ]
    return train_files, validation_files


def masked_l1_loss(
    prediction: torch.Tensor,
    clean: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    if prediction.shape != clean.shape:
        raise ValueError("prediction y clean deben tener la misma forma")
    if mask.shape != (clean.shape[0], 1, *clean.shape[2:]):
        raise ValueError("mask debe tener forma B1HW y coincidir con clean")
    weights = mask.to(dtype=clean.dtype)
    error = (prediction - clean).abs() * weights
    return error.sum() / (weights.sum() * clean.shape[1]).clamp_min(1)


def _mean_loss(
    model: InpaintingUNet,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    batches = 0
    with torch.inference_mode():
        for masked, mask, clean in loader:
            masked = masked.to(device, non_blocking=device.type == "cuda")
            mask = mask.to(device, non_blocking=device.type == "cuda")
            clean = clean.to(device, non_blocking=device.type == "cuda")
            prediction = model(masked, mask)
            total_loss += float(masked_l1_loss(prediction, clean, mask).cpu())
            batches += 1
    if not batches:
        raise ValueError("El conjunto de validación no produjo lotes")
    return total_loss / batches


def train(args: argparse.Namespace) -> dict:
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("epochs y batch-size deben ser positivos; workers no negativo")
    if args.learning_rate <= 0:
        raise ValueError("learning-rate debe ser positivo")
    if args.patch_size < 16:
        raise ValueError("patch-size debe ser al menos 16")
    if args.base_channels < 4:
        raise ValueError("base-channels debe ser como mínimo 4")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Se solicitó CUDA, pero PyTorch no detecta una GPU CUDA disponible")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    dataset_root = args.dataset_dir.resolve()
    _, test_files, train_groups = validate_source_split(dataset_root)
    train_files, validation_files = split_train_validation(train_groups, args.seed)
    train_dataset = InpaintingDataset(
        dataset_root / "train",
        patch_size=args.patch_size,
        seed=args.seed,
        image_paths=train_files,
    )
    validation_dataset = InpaintingDataset(
        dataset_root / "train",
        patch_size=args.patch_size,
        seed=args.seed + 1,
        image_paths=validation_files,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = InpaintingUNet(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        batches = 0
        for masked, mask, clean in train_loader:
            masked = masked.to(device, non_blocking=device.type == "cuda")
            mask = mask.to(device, non_blocking=device.type == "cuda")
            clean = clean.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            prediction = model(masked, mask)
            loss = masked_l1_loss(prediction, clean, mask)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            batches += 1

        if not batches:
            raise ValueError("El conjunto de entrenamiento no produjo lotes")
        train_loss = total_loss / batches
        validation_loss = _mean_loss(model, validation_loader, device)
        row = {
            "epoch": epoch,
            "train_masked_l1": train_loss,
            "validation_masked_l1": validation_loss,
        }
        history.append(row)
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                {
                    "state_dict": {
                        name: value.detach().cpu()
                        for name, value in model.state_dict().items()
                    },
                    "base_channels": args.base_channels,
                    "epoch": epoch,
                    "seed": args.seed,
                    "patch_size": args.patch_size,
                    "learning_rate": args.learning_rate,
                    "best_validation_masked_l1": best_validation_loss,
                },
                output_path,
            )
        print(
            f"Época {epoch}/{args.epochs} - "
            f"train L1 en máscara={train_loss:.6f} - "
            f"val L1 en máscara={validation_loss:.6f}",
            flush=True,
        )

    history_path = output_path.with_name(output_path.stem + "_history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    result = {
        "checkpoint": str(output_path),
        "history": str(history_path),
        "epochs": args.epochs,
        "train_images": len(train_files),
        "validation_images": len(validation_files),
        "test_images_reserved": len(test_files),
        "best_validation_masked_l1": best_validation_loss,
        "test_used_for_model_selection": False,
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "processed" / "inpainting-scenes",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "finetuned" / "inpainting_unet.pth",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    try:
        train(args)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
