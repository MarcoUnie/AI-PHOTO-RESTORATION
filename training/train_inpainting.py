"""Train an inpainting U-Net from clean images and synthetic masks."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.inpainting_network import InpaintingUNet
from services.dataset_service import discover_images, file_sha256
from training.inpainting_data import (
    InpaintingDataset,
    PairedInpaintingDataset,
    build_resized_cache,
)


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


def _gradients(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        image[..., :, 1:] - image[..., :, :-1],
        image[..., 1:, :] - image[..., :-1, :],
    )


def inpainting_loss(
    prediction: torch.Tensor,
    clean: torch.Tensor,
    mask: torch.Tensor,
    gradient_weight: float = 0.5,
) -> torch.Tensor:
    """Masked L1 plus an edge term on the composited result.

    Pure L1 inside the hole drives the network towards blurry averages; matching image
    gradients around and inside the hole keeps texture and avoids visible seams.
    """
    hole_loss = masked_l1_loss(prediction, clean, mask)
    if gradient_weight <= 0:
        return hole_loss
    composite = prediction * mask + clean * (1 - mask)
    region = F.max_pool2d(mask, kernel_size=5, stride=1, padding=2)
    pred_dx, pred_dy = _gradients(composite)
    clean_dx, clean_dy = _gradients(clean)
    region_dx = region[..., :, 1:]
    region_dy = region[..., 1:, :]
    gradient_error = (
        ((pred_dx - clean_dx).abs() * region_dx).sum()
        + ((pred_dy - clean_dy).abs() * region_dy).sum()
    )
    normaliser = ((region_dx.sum() + region_dy.sum()) * clean.shape[1]).clamp_min(1)
    return hole_loss + gradient_weight * gradient_error / normaliser


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("Se solicitó CUDA, pero PyTorch no detecta una GPU CUDA disponible")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Se solicitó MPS, pero PyTorch no detecta Metal disponible")
    return torch.device(name)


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
            masked = masked.to(device)
            mask = mask.to(device)
            clean = clean.to(device)
            prediction = model(masked, mask)
            total_loss += float(masked_l1_loss(prediction, clean, mask))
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
    if args.crops_per_image < 1 or args.cache_max_side < args.patch_size:
        raise ValueError("crops-per-image debe ser positivo y cache-max-side >= patch-size")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.threads))

    dataset_root = args.dataset_dir.resolve()
    _, test_files, train_groups = validate_source_split(dataset_root)
    train_files, validation_files = split_train_validation(train_groups, args.seed)
    if args.paired:
        train_sources, validation_sources = train_files, validation_files
    elif args.cache_dir is not None:
        cache_dir = args.cache_dir.resolve()
        print(f"Preparando caché reducida en {cache_dir}...", flush=True)
        train_sources = build_resized_cache(train_files, cache_dir, args.cache_max_side)
        validation_sources = build_resized_cache(
            validation_files, cache_dir, args.cache_max_side
        )
    else:
        train_sources, validation_sources = train_files, validation_files
    scale_range = (args.min_scale, args.max_scale)
    if args.paired:
        damaged_dir = dataset_root / "damaged" / "train"
        train_dataset = PairedInpaintingDataset(
            dataset_root / "train",
            damaged_dir,
            patch_size=args.patch_size,
            seed=args.seed,
            image_paths=train_sources,
            crops_per_image=args.crops_per_image,
        )
        validation_dataset = PairedInpaintingDataset(
            dataset_root / "train",
            damaged_dir,
            patch_size=args.patch_size,
            seed=args.seed + 1,
            image_paths=validation_sources,
            crops_per_image=4,
        )
    else:
        train_dataset = InpaintingDataset(
            dataset_root / "train",
            patch_size=args.patch_size,
            seed=args.seed,
            image_paths=train_sources,
            crops_per_image=args.crops_per_image,
            scale_range=scale_range,
            grayscale_probability=args.grayscale_probability,
        )
        validation_dataset = InpaintingDataset(
            dataset_root / "train",
            patch_size=args.patch_size,
            seed=args.seed + 1,
            image_paths=validation_sources,
            crops_per_image=4,
            scale_range=scale_range,
            grayscale_probability=args.grayscale_probability,
        )
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_options)
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_options)
    if len(train_loader) == 0:
        raise ValueError("El conjunto de entrenamiento no produjo lotes")

    model = InpaintingUNet(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.learning_rate,
        total_steps=args.epochs * len(train_loader),
        pct_start=0.05,
    )
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")
    history = []
    non_blocking = device.type == "cuda"

    for epoch in range(1, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        batches = 0
        for masked, mask, clean in train_loader:
            masked = masked.to(device, non_blocking=non_blocking)
            mask = mask.to(device, non_blocking=non_blocking)
            clean = clean.to(device, non_blocking=non_blocking)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(masked, mask)
            loss = inpainting_loss(prediction, clean, mask, args.gradient_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach())
            batches += 1

        train_loss = total_loss / batches
        validation_loss = _mean_loss(model, validation_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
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
            f"train pérdida={train_loss:.6f} - "
            f"val L1 en máscara={validation_loss:.6f}"
            + (" (mejor)" if validation_loss == best_validation_loss else ""),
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
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--crops-per-image", type=int, default=8)
    parser.add_argument("--min-scale", type=float, default=0.35)
    parser.add_argument("--max-scale", type=float, default=1.0)
    parser.add_argument("--grayscale-probability", type=float, default=0.3)
    parser.add_argument("--gradient-weight", type=float, default=0.5)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "processed" / "inpainting-cache",
        help="Copias reducidas de las imágenes; usa '' para desactivar",
    )
    parser.add_argument("--cache-max-side", type=int, default=1024)
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Entrena con pares dañados/restaurados reales",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    args = parser.parse_args()
    if args.cache_dir is not None and str(args.cache_dir) in ("", "."):
        args.cache_dir = None
    try:
        train(args)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
