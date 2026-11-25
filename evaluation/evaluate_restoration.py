"""Evaluate synthetic restoration cases against their clean references."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from evaluation.metrics import psnr, ssim
from models.restoration_network import RestorationCNN
from training.restoration_data import (
    DEGRADATION_TYPES,
    IMAGE_EXTENSIONS,
    add_synthetic_scratches,
    apply_degradation,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_SEVERITIES: dict[str, float | int] = {
    "gaussian_noise": 25,
    "gaussian_blur": 1.2,
    "jpeg": 35,
    "low_resolution": 4,
    "scratches": 4,
}


def load_model(checkpoint_path: Path) -> RestorationCNN:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = RestorationCNN(
        channels=int(checkpoint["channels"]),
        blocks=int(checkpoint["blocks"]),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model


def evaluate(args: argparse.Namespace) -> dict:
    if args.max_edge < 16 or args.limit < 0 or args.save_images < 0:
        raise ValueError("max-edge debe ser >= 16; limit y save-images no pueden ser negativos")
    test_dir = args.dataset_dir / "test"
    images = sorted(
        path
        for path in test_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ) if test_dir.is_dir() else []
    if not images:
        raise FileNotFoundError(f"No hay imágenes limpias de test en {test_dir}")
    available_images = len(images)
    if args.limit:
        images = images[:args.limit]

    torch.set_num_threads(min(2, torch.get_num_threads()))
    model = load_model(args.checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | float]] = []

    for image_index, path in enumerate(images):
        with Image.open(path) as opened:
            reference_image = ImageOps.exif_transpose(opened).convert("RGB")
            reference_image.thumbnail((args.max_edge, args.max_edge), Image.Resampling.LANCZOS)
        reference = np.asarray(reference_image, dtype=np.uint8)

        for kind in DEGRADATION_TYPES:
            rng = np.random.default_rng(args.seed + image_index)
            scratch_region = None
            if kind == "scratches":
                degraded, mask = add_synthetic_scratches(
                    reference, rng, int(TEST_SEVERITIES[kind])
                )
                scratch_region = mask >= 0.1
            else:
                degraded = apply_degradation(reference, kind, rng, TEST_SEVERITIES[kind])
            input_tensor = torch.from_numpy(
                degraded.transpose(2, 0, 1).copy()
            ).unsqueeze(0).float() / 255.0
            with torch.inference_mode():
                restored = model(input_tensor).squeeze(0).clamp(0, 1)
            restored_array = np.round(
                restored.numpy().transpose(1, 2, 0) * 255
            ).astype(np.uint8)
            input_psnr = psnr(reference, degraded)
            restored_psnr = psnr(reference, restored_array)
            input_ssim = ssim(reference, degraded)
            restored_ssim = ssim(reference, restored_array)
            damaged_region_input_psnr = ""
            damaged_region_restored_psnr = ""
            if scratch_region is not None:
                damaged_region_input_psnr = psnr(
                    reference[scratch_region], degraded[scratch_region]
                )
                damaged_region_restored_psnr = psnr(
                    reference[scratch_region], restored_array[scratch_region]
                )
            rows.append(
                {
                    "image": path.name,
                    "degradation": kind,
                    "psnr_input": input_psnr,
                    "psnr_restored": restored_psnr,
                    "psnr_delta": restored_psnr - input_psnr,
                    "ssim_input": input_ssim,
                    "ssim_restored": restored_ssim,
                    "ssim_delta": restored_ssim - input_ssim,
                    "psnr_scratch_region_input": damaged_region_input_psnr,
                    "psnr_scratch_region_restored": damaged_region_restored_psnr,
                }
            )
            if image_index < args.save_images:
                preview_dir = args.output_dir / "previews"
                preview_dir.mkdir(exist_ok=True)
                Image.fromarray(degraded).save(preview_dir / f"{path.stem}_{kind}_input.png")
                Image.fromarray(restored_array).save(preview_dir / f"{path.stem}_{kind}_restored.png")
        if (image_index + 1) % 20 == 0:
            print(f"Evaluadas {image_index + 1}/{len(images)} imágenes", flush=True)

    metrics_path = args.output_dir / "per_image_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    metrics_by_degradation = {}
    for kind in DEGRADATION_TYPES:
        group = [row for row in rows if row["degradation"] == kind]
        metrics_by_degradation[kind] = {
            metric: float(np.mean([row[metric] for row in group]))
            for metric in (
                "psnr_input",
                "psnr_restored",
                "psnr_delta",
                "ssim_input",
                "ssim_restored",
                "ssim_delta",
            )
        }
        if kind == "scratches":
            metrics_by_degradation[kind]["psnr_scratch_region_input"] = float(
                np.mean([row["psnr_scratch_region_input"] for row in group])
            )
            metrics_by_degradation[kind]["psnr_scratch_region_restored"] = float(
                np.mean([row["psnr_scratch_region_restored"] for row in group])
            )
    summary = {
        "test_images_available": available_images,
        "test_images_evaluated": len(images),
        "degradation_cases": list(DEGRADATION_TYPES),
        "severity": TEST_SEVERITIES,
        "evaluation_max_edge": args.max_edge,
        "seed": args.seed,
        "metrics_by_degradation": metrics_by_degradation,
        "metrics_csv": str(metrics_path),
        "note": (
            "Synthetic paired benchmark on held-out clean images. It does not measure "
            "realistic scratches, fading, colorization, or real-world restoration."
        ),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "processed" / "div2k-80-20-seed-42",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "results" / "restoration-cnn",
    )
    parser.add_argument("--max-edge", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0, help="Limita el número de imágenes para pruebas")
    parser.add_argument("--save-images", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args), indent=2))
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
