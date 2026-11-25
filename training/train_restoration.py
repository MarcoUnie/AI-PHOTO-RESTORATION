"""Train a compact restoration CNN from clean DIV2K images and synthetic pairs."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from models.restoration_network import RestorationCNN
from services.dataset_service import file_sha256
from training.restoration_data import DEGRADATION_TYPES, IMAGE_EXTENSIONS, RestorationDataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def restoration_loss(
    restored: torch.Tensor,
    clean: torch.Tensor,
    scratch_mask: torch.Tensor,
    scratch_loss_weight: float,
) -> torch.Tensor:
    weights = 1 + scratch_mask * scratch_loss_weight
    weighted_error = (restored - clean).abs() * weights
    return weighted_error.sum() / (weights.sum() * restored.shape[1]).clamp_min(1)


def validate_source_split(dataset_root: Path) -> tuple[Path, Path]:
    train_dir = dataset_root / "train"
    test_dir = dataset_root / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"Se esperan carpetas train/ y test/ dentro de {dataset_root}; "
            "separe las fotos originales antes de generar degradaciones."
        )
    train_images = sorted(
        path for path in train_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    test_images = sorted(
        path for path in test_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not train_images or not test_images:
        raise ValueError("El split debe contener imágenes tanto en train como en test")
    if {path.name for path in train_images} & {path.name for path in test_images}:
        raise ValueError("Hay nombres de imagen compartidos entre train y test")
    expected_train = round((len(train_images) + len(test_images)) * 0.80)
    if len(train_images) != expected_train:
        raise ValueError("El entrenamiento requiere el split acordado 80/20 entre train y test")

    hashes = {
        "train": {file_sha256(path) for path in train_images},
        "test": {file_sha256(path) for path in test_images},
    }
    if hashes["train"] & hashes["test"]:
        raise ValueError("Hay imágenes idénticas en train y test; se detiene para evitar fuga de datos")
    return train_dir, test_dir


def train(args: argparse.Namespace) -> Path:
    if args.steps < 1 or args.batch_size < 1:
        raise ValueError("steps y batch-size deben ser positivos")
    if args.learning_rate <= 0:
        raise ValueError("learning-rate debe ser positivo")
    if args.scratch_loss_weight < 0:
        raise ValueError("scratch-loss-weight no puede ser negativo")
    dataset_root = args.dataset_dir.resolve()
    train_dir, _ = validate_source_split(dataset_root)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Se solicitó CUDA, pero PyTorch no detecta una GPU CUDA disponible")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    degradation_types = tuple(
        kind for kind in args.focus_degradations.split(",") if kind
    )
    if any(kind not in DEGRADATION_TYPES for kind in degradation_types):
        raise ValueError(f"Degradaciones desconocidas; opciones: {', '.join(DEGRADATION_TYPES)}")
    dataset = RestorationDataset(
        train_dir,
        patch_size=args.patch_size,
        degradation_types=degradation_types,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=RandomSampler(dataset, replacement=True, num_samples=args.steps * args.batch_size),
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    model = RestorationCNN(channels=args.channels, blocks=args.blocks)
    initialized_from = None
    if args.init_checkpoint:
        init_path = args.init_checkpoint.resolve()
        checkpoint = torch.load(init_path, map_location="cpu", weights_only=True)
        if (int(checkpoint["channels"]), int(checkpoint["blocks"])) != (
            args.channels,
            args.blocks,
        ):
            raise ValueError("La arquitectura debe coincidir con la del checkpoint inicial")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        initialized_from = str(init_path)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    model.train()

    for step, (degraded, clean, scratch_mask) in enumerate(loader, start=1):
        degraded = degraded.to(device, non_blocking=device.type == "cuda")
        clean = clean.to(device, non_blocking=device.type == "cuda")
        scratch_mask = scratch_mask.to(device, non_blocking=device.type == "cuda").unsqueeze(1)
        optimizer.zero_grad(set_to_none=True)
        restored = model(degraded)
        loss = restoration_loss(
            restored,
            clean,
            scratch_mask,
            args.scratch_loss_weight,
        )
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            print(f"Paso {step}/{args.steps} - L1: {loss.item():.6f}", flush=True)

    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {
                name: value.detach().cpu() for name, value in model.state_dict().items()
            },
            "channels": args.channels,
            "blocks": args.blocks,
            "steps": args.steps,
            "seed": args.seed,
            "patch_size": args.patch_size,
            "degradations": list(degradation_types),
            "scratch_loss_weight": args.scratch_loss_weight,
            "initialized_from": initialized_from,
        },
        output_path,
    )
    print(f"Checkpoint guardado en: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "processed" / "div2k-80-20-seed-42",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "models" / "finetuned" / "restoration_cnn_div2k_seed42.pth",
    )
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument(
        "--focus-degradations",
        default=",".join(DEGRADATION_TYPES),
        help="Lista separada por comas; use all degradations by default",
    )
    parser.add_argument("--scratch-loss-weight", type=float, default=3.0)
    parser.add_argument("--init-checkpoint", type=Path)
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
