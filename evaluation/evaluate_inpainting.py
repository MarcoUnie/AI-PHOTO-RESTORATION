"""Evaluate the inpainting checkpoint once on the retained test split.

Each test image is reduced, given a reproducible synthetic mask, and filled by the U-Net
and by OpenCV Telea. The app uses Navier-Stokes as its OpenCV fallback. Metrics are measured
inside the mask only.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from evaluation.metrics import psnr
from models.inpainting_network import InpaintingUNet
from services.dataset_service import discover_images
from training.inpainting_data import generate_inpainting_mask


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _masked_scores(reference: np.ndarray, candidate: np.ndarray, holes: np.ndarray) -> dict:
    ref = reference[holes].astype(np.float64)
    cand = candidate[holes].astype(np.float64)
    return {
        "l1": float(np.abs(ref - cand).mean() / 255.0),
        "psnr": psnr(ref.reshape(-1, 1, 3), cand.reshape(-1, 1, 3)),
    }


def evaluate(args: argparse.Namespace) -> dict:
    images = discover_images(args.dataset_dir / "test")
    if not images:
        raise FileNotFoundError(f"No hay imágenes de test en {args.dataset_dir / 'test'}")
    if args.limit:
        images = images[: args.limit]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = InpaintingUNet(base_channels=int(checkpoint["base_channels"]))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, path in enumerate(images):
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((args.max_edge, args.max_edge), Image.Resampling.LANCZOS)
        clean = np.asarray(image)
        rng = np.random.default_rng(args.seed + index)
        holes = generate_inpainting_mask(clean.shape[0], clean.shape[1], rng).astype(bool)
        damaged = clean.copy()
        damaged[holes] = 0

        with torch.inference_mode():
            tensor = torch.from_numpy(damaged.transpose(2, 0, 1).copy()).unsqueeze(0) / 255.0
            mask = torch.from_numpy(holes.astype(np.float32))[None, None]
            prediction = model(tensor.float(), mask)[0].permute(1, 2, 0).numpy()
        unet = damaged.copy()
        unet[holes] = np.rint(prediction * 255).astype(np.uint8)[holes]
        telea = cv2.inpaint(damaged, holes.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)

        row = {"image": path.name, "mask_coverage": float(holes.mean())}
        for name, result in (("unet", unet), ("opencv_telea", telea)):
            for metric, value in _masked_scores(clean, result, holes).items():
                row[f"{name}_{metric}"] = value
        rows.append(row)
        if index < args.save_examples:
            strip = np.concatenate((damaged, telea, unet, clean), axis=1)
            Image.fromarray(strip).save(args.output_dir / f"{path.stem}_damaged_telea_unet_clean.png")

    with (args.output_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "images": len(rows),
        "checkpoint": str(args.checkpoint),
        **{
            f"mean_{key}": float(np.mean([row[key] for row in rows]))
            for key in rows[0]
            if key not in ("image",)
        },
        "unet_better_l1_ratio": float(
            np.mean([row["unet_l1"] < row["opencv_telea_l1"] for row in rows])
        ),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "processed" / "inpainting-scenes",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "finetuned" / "inpainting_unet.pth",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "results" / "inpainting",
    )
    parser.add_argument("--max-edge", type=int, default=768)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save-examples", type=int, default=8)
    args = parser.parse_args()
    try:
        evaluate(args)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
