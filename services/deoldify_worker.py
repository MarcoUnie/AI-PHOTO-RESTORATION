"""Run DeOldify Stable inside its isolated legacy Python environment."""

import os
from pathlib import Path
import sys

from PIL import Image


DEOLDIFY_COMMIT = "5f86c28923799036ad4b1bf7af8c629ac65efd75"


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit("Uso: deoldify_worker.py entrada salida directorio_modelo")

    input_path, output_path, model_root = (
        Path(argument).resolve() for argument in sys.argv[1:]
    )
    weights = model_root / "models" / "ColorizeStable_gen.pth"
    if not weights.is_file():
        raise FileNotFoundError(f"Faltan los pesos DeOldify Stable: {weights}")

    project_root = Path(__file__).resolve().parent.parent
    deoldify_root = (
        project_root
        / ".venv-deoldify"
        / f"DeOldify-{DEOLDIFY_COMMIT}"
    )
    if not deoldify_root.is_dir():
        raise FileNotFoundError(f"Falta el código DeOldify: {deoldify_root}")
    sys.path.insert(0, str(deoldify_root))
    os.chdir(deoldify_root)

    from deoldify import device
    from deoldify.device_id import DeviceId

    device.set(DeviceId.CPU)

    import torch

    torch.set_num_threads(4)

    from deoldify.filters import ColorizerFilter
    from deoldify.generators import gen_inference_wide

    learner = gen_inference_wide(
        root_folder=model_root,
        weights_name="ColorizeStable_gen",
    )
    colorizer = ColorizerFilter(learn=learner)
    with Image.open(input_path) as opened:
        source = opened.convert("RGB")
    result = colorizer.filter(
        orig_image=source,
        filtered_image=source,
        render_factor=35,
        post_process=True,
    )
    result.save(output_path)


if __name__ == "__main__":
    main()
