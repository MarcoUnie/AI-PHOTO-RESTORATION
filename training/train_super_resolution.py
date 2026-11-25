"""Run a small CPU fine-tuning pilot using the official Real-ESRGAN trainer."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_COMMIT = "a4abfb2979a7bbff3f69f58f58ae324608821e27"


def build_cpu_config(
    upstream_root: Path,
    dataset_root: Path,
    generator_weights: Path,
    discriminator_weights: Path,
    iterations: int,
    gt_size: int,
    seed: int,
) -> Path:
    if not 1 <= iterations <= 100:
        raise ValueError("El piloto CPU admite entre 1 y 100 iteraciones")
    if gt_size < 32 or gt_size % 4:
        raise ValueError("gt_size debe ser múltiplo de 4 y como mínimo 32")
    template = upstream_root / "options" / "finetune_realesrgan_x4plus.yml"
    if not template.is_file():
        raise FileNotFoundError(f"No se encontró la configuración oficial: {template}")

    config = yaml.safe_load(template.read_text(encoding="utf-8"))
    config["name"] = f"realesrgan_div2k_cpu_{iterations}iter_seed{seed}"
    config["num_gpu"] = 0
    config["manual_seed"] = seed
    config["gt_size"] = gt_size
    config["queue_size"] = 4
    train = config["datasets"]["train"]
    train["name"] = "DIV2K-train-80"
    train["dataroot_gt"] = str(dataset_root)
    train["meta_info"] = str(dataset_root / "train_meta_info.txt")
    train["gt_size"] = gt_size
    train["batch_size_per_gpu"] = 1
    train["num_worker_per_gpu"] = 0
    train["dataset_enlarge_ratio"] = 1
    train["prefetch_mode"] = "cpu"
    config["path"]["pretrain_network_g"] = str(generator_weights)
    config["path"]["pretrain_network_d"] = str(discriminator_weights)
    config["path"]["resume_state"] = None
    config["train"]["total_iter"] = iterations
    config["train"]["scheduler"]["milestones"] = [iterations + 1]
    config["logger"]["print_freq"] = 1
    config["logger"]["save_checkpoint_freq"] = iterations
    config["logger"]["use_tb_logger"] = False
    config["logger"]["wandb"] = None
    config["dist_params"]["backend"] = "gloo"

    output = PROJECT_ROOT / "models" / "checkpoints" / f"cpu_pilot_{iterations}iter.yml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return output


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
    parser.add_argument(
        "--generator-weights",
        type=Path,
        default=PROJECT_ROOT / "models" / "pretrained" / "RealESRNet_x4plus.pth",
    )
    parser.add_argument(
        "--discriminator-weights",
        type=Path,
        default=PROJECT_ROOT / "models" / "pretrained" / "RealESRGAN_x4plus_netD.pth",
    )
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--gt-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Falta PyTorch. Instala el entorno de entrenamiento indicado en README.md.") from exc
    if torch.cuda.is_available():
        print("CUDA está disponible; este comando fuerza el piloto CPU.")
    torch.set_num_threads(2)

    for path in (
        args.dataset_dir / "train",
        args.dataset_dir / "test",
        args.generator_weights,
        args.discriminator_weights,
        args.upstream_dir / "realesrgan" / "train.py",
    ):
        if not path.exists():
            raise SystemExit(f"Falta el recurso requerido: {path}")
    expected_commit = subprocess.run(
        ["git", "-C", str(args.upstream_dir), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if expected_commit != UPSTREAM_COMMIT:
        raise SystemExit(f"Real-ESRGAN debe estar fijado en {UPSTREAM_COMMIT}, no {expected_commit}")
    model_source = args.upstream_dir / "realesrgan" / "models" / "realesrgan_model.py"
    if ".to(self.device)" not in model_source.read_text(encoding="utf-8"):
        raise SystemExit("Falta el parche CPU trazable; vuelve a ejecutar prepare_realesrgan_environment")

    run_name = f"realesrgan_div2k_cpu_{args.iterations}iter_seed{args.seed}"
    experiment_dir = args.upstream_dir / "experiments" / run_name
    output_checkpoint = PROJECT_ROOT / "models" / "finetuned" / f"{run_name}.pth"
    if experiment_dir.exists() or output_checkpoint.exists():
        raise FileExistsError(f"El experimento ya existe; usa otra semilla para evitar sobrescribirlo: {run_name}")

    config_path = build_cpu_config(
        args.upstream_dir,
        args.dataset_dir,
        args.generator_weights,
        args.discriminator_weights,
        args.iterations,
        args.gt_size,
        args.seed,
    )
    command = [
        sys.executable,
        "realesrgan/train.py",
        "-opt",
        str(config_path),
        "--launcher",
        "none",
    ]
    print(f"Entrenamiento CPU acotado: {args.iterations} iteraciones, patch {args.gt_size}x{args.gt_size}")
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["OMP_NUM_THREADS"] = "2"
    environment["MKL_NUM_THREADS"] = "2"
    subprocess.run(command, cwd=args.upstream_dir, check=True, env=environment)
    trained_checkpoint = experiment_dir / "models" / "net_g_latest.pth"
    if not trained_checkpoint.is_file():
        raise FileNotFoundError(f"El trainer no produjo el checkpoint esperado: {trained_checkpoint}")
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trained_checkpoint, output_checkpoint)
    print(f"Checkpoint guardado en: {output_checkpoint}")


if __name__ == "__main__":
    main()
