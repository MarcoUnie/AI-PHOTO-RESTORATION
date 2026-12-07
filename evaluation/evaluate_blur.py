"""Evaluate a blur checkpoint once on the retained OpenPhoto test split."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from evaluation.metrics import psnr, ssim
from models.restoration_network import RestorationCNN


PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def evaluate(args: argparse.Namespace) -> dict:
    if args.max_edge < 16:
        raise ValueError("max-edge debe ser >= 16")
    test_dir = args.dataset_dir / "test"
    images = sorted(path for path in test_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS) if test_dir.is_dir() else []
    if not images:
        raise FileNotFoundError("No hay imágenes limpias de test")
    if args.limit:
        images = images[:args.limit]

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = RestorationCNN(channels=int(checkpoint["channels"]), blocks=int(checkpoint["blocks"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_index, path in enumerate(images):
        with Image.open(path) as opened:
            reference_image = ImageOps.exif_transpose(opened).convert("RGB")
            reference_image.thumbnail((args.max_edge, args.max_edge), Image.Resampling.LANCZOS)
        reference = np.asarray(reference_image, dtype=np.uint8)
        rng = np.random.default_rng(args.seed + image_index)
        sigma = float(rng.uniform(args.sigma_min, args.sigma_max))
        kernel_size = max(3, int(np.ceil(sigma * 4)) | 1)
        degraded = cv2.GaussianBlur(reference, (kernel_size, kernel_size), sigmaX=sigma)

        input_tensor = torch.from_numpy(degraded.transpose(2, 0, 1).copy()).unsqueeze(0).float() / 255.0
        start_time = time.perf_counter()
        with torch.inference_mode():
            restored = model(input_tensor).squeeze(0).clamp(0, 1)
        inference_ms = (time.perf_counter() - start_time) * 1000.0
        restored_array = np.round(restored.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)

        input_psnr = psnr(reference, degraded)
        restored_psnr = psnr(reference, restored_array)
        input_ssim = ssim(reference, degraded)
        restored_ssim = ssim(reference, restored_array)
        rows.append({
            "image": path.name,
            "sigma": sigma,
            "psnr_input": input_psnr,
            "psnr_restored": restored_psnr,
            "psnr_delta": restored_psnr - input_psnr,
            "ssim_input": input_ssim,
            "ssim_restored": restored_ssim,
            "ssim_delta": restored_ssim - input_ssim,
            "inference_ms": inference_ms,
        })

        if image_index < args.save_images:
            preview_dir = args.output_dir / "previews"
            preview_dir.mkdir(exist_ok=True)
            Image.fromarray(degraded).save(preview_dir / f"{path.stem}_input.png")
            Image.fromarray(restored_array).save(preview_dir / f"{path.stem}_restored.png")
            comparison = Image.new("RGB", (reference.shape[1] * 3, reference.shape[0]))
            comparison.paste(reference_image, (0, 0))
            comparison.paste(Image.fromarray(degraded), (reference.shape[1], 0))
            comparison.paste(Image.fromarray(restored_array), (reference.shape[1] * 2, 0))
            comparison.save(preview_dir / f"{path.stem}_comparison.png")

    csv_path = args.output_dir / "per_image_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "test_images_available": len(sorted(path for path in (args.dataset_dir / "test").iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)),
        "test_images_evaluated": len(images),
        "partial_evaluation": bool(args.limit),
        "seed": args.seed,
        "sigma_range": [args.sigma_min, args.sigma_max],
        "max_edge": args.max_edge,
        "psnr_input_mean": float(np.mean([row["psnr_input"] for row in rows])),
        "psnr_restored_mean": float(np.mean([row["psnr_restored"] for row in rows])),
        "psnr_delta_mean": float(np.mean([row["psnr_delta"] for row in rows])),
        "ssim_input_mean": float(np.mean([row["ssim_input"] for row in rows])),
        "ssim_restored_mean": float(np.mean([row["ssim_restored"] for row in rows])),
        "ssim_delta_mean": float(np.mean([row["ssim_delta"] for row in rows])),
        "psnr_delta_std": float(np.std([row["psnr_delta"] for row in rows])),
        "ssim_delta_std": float(np.std([row["ssim_delta"] for row in rows])),
        "inference_ms_mean": float(np.mean([row["inference_ms"] for row in rows])),
        "inference_ms_std": float(np.std([row["inference_ms"] for row in rows])),
        "metrics_csv": str(csv_path),
        "note": "One-time retained-test evaluation for a blur pilot; not a full final model result.",
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed" / "openphoto-pilot-seed-42")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "evaluation" / "results" / "openphoto-blur-pilot")
    parser.add_argument("--sigma-min", type=float, default=0.8)
    parser.add_argument("--sigma-max", type=float, default=1.8)
    parser.add_argument("--max-edge", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-images", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args), indent=2))
    except (FileNotFoundError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
