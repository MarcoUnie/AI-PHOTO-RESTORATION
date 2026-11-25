"""Evaluate Real-ESRGAN and a bicubic baseline on the held-out DIV2K test split."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from evaluation.metrics import psnr, ssim

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_generator(source_dir: Path, checkpoint_path: Path):
    import torch

    sys.path.insert(0, str(source_dir))
    from basicsr.archs.rrdbnet_arch import RRDBNet

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("params_ema", checkpoint.get("params"))
    if state is None:
        raise ValueError(f"No se encontró params_ema/params en {checkpoint_path}")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def evaluate(args: argparse.Namespace) -> dict[str, float]:
    import torch

    torch.set_num_threads(2)
    models = {
        "baseline": load_generator(args.upstream_dir, args.baseline_checkpoint),
        "finetuned": load_generator(args.upstream_dir, args.checkpoint),
    }
    test_images = sorted((args.dataset_dir / "test").glob("*.png"))
    if not test_images:
        raise FileNotFoundError(f"No hay imágenes test en {args.dataset_dir / 'test'}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in test_images:
        with Image.open(path) as opened:
            target = ImageOps.exif_transpose(opened).convert("RGB")
            target.thumbnail((args.max_edge, args.max_edge), Image.Resampling.LANCZOS)
        width = max(4, target.width - target.width % 4)
        height = max(4, target.height - target.height % 4)
        target = target.crop((0, 0, width, height))
        low_resolution = target.resize((width // 4, height // 4), Image.Resampling.BICUBIC)
        bicubic = low_resolution.resize((width, height), Image.Resampling.BICUBIC)
        lr_array = np.asarray(low_resolution, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(lr_array.transpose(2, 0, 1)).unsqueeze(0)
        reference = np.asarray(target, dtype=np.uint8)
        bicubic_array = np.asarray(bicubic, dtype=np.uint8)
        row = {
            "image": path.name,
            "psnr_bicubic": psnr(reference, bicubic_array),
            "ssim_bicubic": ssim(reference, bicubic_array),
        }
        for label, model in models.items():
            with torch.inference_mode():
                restored = model(tensor).squeeze(0).clamp(0, 1).numpy().transpose(1, 2, 0)
            restored = np.round(restored * 255).astype(np.uint8)
            row[f"psnr_{label}"] = psnr(reference, restored)
            row[f"ssim_{label}"] = ssim(reference, restored)
            if args.save_images and len(rows) < args.save_images:
                Image.fromarray(restored).save(args.output_dir / f"{path.stem}_{label}.png")
        rows.append(row)
        if len(rows) % 20 == 0:
            print(f"Evaluadas {len(rows)}/{len(test_images)} imágenes", flush=True)

    metrics_path = args.output_dir / "per_image_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "test_images": len(rows),
        "evaluation_max_edge": args.max_edge,
        "mean_psnr_bicubic": float(np.mean([row["psnr_bicubic"] for row in rows])),
        "mean_ssim_bicubic": float(np.mean([row["ssim_bicubic"] for row in rows])),
        "mean_psnr_baseline": float(np.mean([row["psnr_baseline"] for row in rows])),
        "mean_ssim_baseline": float(np.mean([row["ssim_baseline"] for row in rows])),
        "mean_psnr_finetuned": float(np.mean([row["psnr_finetuned"] for row in rows])),
        "mean_ssim_finetuned": float(np.mean([row["ssim_finetuned"] for row in rows])),
        "metrics_csv": str(metrics_path),
        "note": "Synthetic bicubic x4 benchmark; not a measure of real-world restoration quality.",
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=PROJECT_ROOT / "datasets" / "processed" / "div2k-80-20-seed-42",
    )
    parser.add_argument(
        "--upstream-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "pretrained" / "realesrgan-source",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--baseline-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "pretrained" / "RealESRNet_x4plus.pth",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "results" / "realesrgan-cpu-pilot",
    )
    parser.add_argument("--max-edge", type=int, default=128)
    parser.add_argument("--save-images", type=int, default=4)
    args = parser.parse_args()
    if args.max_edge <= 0 or args.save_images < 0:
        parser.error("--max-edge debe ser positivo y --save-images no puede ser negativo")
    print(json.dumps(evaluate(args), indent=2))


if __name__ == "__main__":
    main()
