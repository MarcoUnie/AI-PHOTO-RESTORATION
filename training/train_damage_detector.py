"""Train a damage-mask detector from damaged/pristine photo pairs."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.damage_detector_network import DamageDetectorUNet
from services.dataset_service import discover_images, file_sha256
from training.inpainting_data import DamageDetectionDataset
from training.train_inpainting import resolve_device


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def detector_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError("prediction y target deben tener la misma forma")
    binary_cross_entropy = F.binary_cross_entropy(prediction, target)
    intersection = (prediction * target).sum(dim=(1, 2, 3))
    union = (prediction + target).sum(dim=(1, 2, 3)) - intersection
    dice = (2 * intersection + 1) / (union + 1)
    return binary_cross_entropy + (1 - dice).mean()


def detector_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> tuple[float, float, float]:
    predicted = prediction >= 0.5
    target = target >= 0.5
    true_positive = (predicted & target).sum().item()
    false_positive = (predicted & ~target).sum().item()
    false_negative = (~predicted & target).sum().item()
    union = true_positive + false_positive + false_negative
    intersection_over_union = true_positive / union if union else 1.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 1.0
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 1.0
    return intersection_over_union, recall, precision


def _mean_metrics(
    model: DamageDetectorUNet,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    totals = np.zeros(3, dtype=np.float64)
    batches = 0
    with torch.inference_mode():
        for damaged, mask in loader:
            prediction = model(damaged.to(device))
            metrics = detector_metrics(prediction.cpu(), mask)
            totals += metrics
            batches += 1
    if not batches:
        raise ValueError("El conjunto de validación no produjo lotes")
    return tuple(float(value) for value in totals / batches)


def train(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.threads))

    dataset_root = args.dataset_dir.resolve()
    train_files = discover_images(dataset_root / "train")
    test_files = discover_images(dataset_root / "test")
    if not train_files or not test_files:
        raise FileNotFoundError("Se esperan imágenes en train y test")
    train_hashes = {file_sha256(path) for path in train_files}
    test_hashes = {file_sha256(path) for path in test_files}
    if train_hashes & test_hashes:
        raise ValueError("Hay imágenes idénticas entre train y test")
    validation_count = max(1, round(len(train_files) * 0.1))
    validation_files = train_files[-validation_count:]
    train_files = train_files[:-validation_count]
    if not train_files:
        raise ValueError("No hay suficientes imágenes de entrenamiento")

    damaged_dir = dataset_root / "damaged" / "train"
    train_dataset = DamageDetectionDataset(
        dataset_root / "train",
        damaged_dir,
        patch_size=args.patch_size,
        seed=args.seed,
        image_paths=train_files,
        crops_per_image=args.crops_per_image,
    )
    validation_dataset = DamageDetectionDataset(
        dataset_root / "train",
        damaged_dir,
        patch_size=args.patch_size,
        seed=args.seed + 1,
        image_paths=validation_files,
        crops_per_image=2,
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

    model = DamageDetectorUNet(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_iou = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_dataset.set_epoch(epoch)
        total_loss = 0.0
        batches = 0
        for damaged, mask in train_loader:
            damaged = damaged.to(device)
            mask = mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(damaged)
            loss = detector_loss(prediction, mask)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        iou, recall, precision = _mean_metrics(model, validation_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / batches,
                "validation_iou": iou,
                "validation_recall": recall,
                "validation_precision": precision,
            }
        )
        if iou > best_iou:
            best_iou = iou
            torch.save(
                {
                    "state_dict": {
                        name: value.detach().cpu()
                        for name, value in model.state_dict().items()
                    },
                    "base_channels": args.base_channels,
                    "epoch": epoch,
                    "validation_iou": iou,
                    "validation_recall": recall,
                    "validation_precision": precision,
                },
                output_path,
            )
        print(
            f"Época {epoch}/{args.epochs} - "
            f"IoU={iou:.4f} - recall={recall:.4f} - precision={precision:.4f}",
            flush=True,
        )

    history_path = output_path.with_name(output_path.stem + "_history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "checkpoint": str(output_path),
        "history": str(history_path),
        "best_validation_iou": best_iou,
        "test_used_for_model_selection": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "processed" / "openphoto-80-20-seed-42",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "finetuned" / "damage_detector.pth",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patch-size", type=int, default=128)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--crops-per-image", type=int, default=4)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
    )
    args = parser.parse_args()
    print(json.dumps(train(args), indent=2))


if __name__ == "__main__":
    main()
