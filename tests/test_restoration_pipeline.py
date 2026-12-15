from PIL import Image
import cv2
import numpy as np
import pytest
import torch

from models.inpainting_network import InpaintingUNet
from services.restoration_pipeline import RestorationPipeline
from services.restoration_service import RestorationFlow
from services.processing_worker import ProcessingWorker


class StubStage:
    def __init__(self, name):
        self.name = name

    def run(self, image):
        return type("Result", (), {"name": self.name, "image": image, "changed": True})()


def stub_pipeline(tmp_path):
    pipeline = RestorationPipeline(tmp_path)
    pipeline._stages = {
        "restore": StubStage("desenfoque"),
        "inpaint": StubStage("reparación"),
        "colorize": StubStage("colorización"),
    }
    return pipeline


def test_flow_always_uses_required_model_order():
    flow = RestorationFlow.from_names(["colorize", "inpaint", "restore"])

    assert flow.ordered_tasks() == ["restore", "inpaint", "colorize"]


def test_face_restoration_is_not_a_supported_task(tmp_path):
    with pytest.raises(ValueError, match="Tareas desconocidas: face_restore"):
        RestorationFlow.from_names(["face_restore"])

    pipeline = stub_pipeline(tmp_path)
    with pytest.raises(ValueError, match="Tareas desconocidas: face_restore"):
        pipeline.run(Image.new("RGB", (32, 32)), ["face_restore"])


def test_damage_stage_removes_long_diagonal_line(tmp_path):
    pipeline = RestorationPipeline(tmp_path)
    pipeline._stages["restore"] = StubStage("desenfoque")
    image = Image.new("RGB", (256, 256), "gray")
    pixels = np.asarray(image).copy()
    cv2.line(pixels, (20, 220), (235, 35), (230, 230, 230), 4)
    image = Image.fromarray(pixels)

    output, results = pipeline.run(image, ["inpaint"])

    assert results[0].changed
    assert np.count_nonzero(np.asarray(output) != pixels) > 100


def test_damage_stage_repairs_full_width_of_long_diagonal_damage(tmp_path):
    pipeline = RestorationPipeline(tmp_path)
    pipeline._stages["restore"] = StubStage("desenfoque")
    image = Image.new("RGB", (256, 256), "gray")
    pixels = np.asarray(image).copy()
    cv2.line(pixels, (20, 220), (235, 35), (20, 20, 20), 18)
    image = Image.fromarray(pixels)

    output, results = pipeline.run(image, ["inpaint"])

    restored = np.asarray(output)
    assert results[0].changed
    assert np.count_nonzero(np.max(restored, axis=2) < 80) == 0


def test_damage_stage_fills_large_interior_white_hole(tmp_path):
    pipeline = RestorationPipeline(tmp_path)
    pipeline._stages["restore"] = StubStage("desenfoque")
    pixels = np.full((256, 256, 3), 128, dtype=np.uint8)
    cv2.rectangle(pixels, (80, 80), (176, 176), (255, 255, 255), -1)

    output, results = pipeline.run(Image.fromarray(pixels), ["inpaint"])

    restored = np.asarray(output)
    assert results[0].changed
    assert np.count_nonzero(np.max(restored[80:177, 80:177], axis=2) > 220) == 0


def test_damage_detector_recognizes_flat_bright_hole():
    from models.damage_detector import DamageMaskDetector

    gray = np.full((256, 256), 128, dtype=np.uint8)
    cv2.rectangle(gray, (80, 80), (176, 176), 255, -1)

    damage, white_hole = DamageMaskDetector.detect(gray)

    assert np.count_nonzero(white_hole) > 5000
    assert np.count_nonzero(damage) > 5000


def test_damage_detector_recognizes_multiple_bright_holes_across_image():
    from models.damage_detector import DamageMaskDetector

    gray = np.full((256, 256), 128, dtype=np.uint8)
    centers = ((30, 30), (210, 30), (30, 190), (200, 190))
    for center_x, center_y in centers:
        cv2.rectangle(
            gray,
            (center_x, center_y),
            (center_x + 39, center_y + 39),
            255,
            -1,
        )

    _, white_hole = DamageMaskDetector.detect(gray)

    assert all(white_hole[y + 20, x + 20] > 0 for x, y in centers)


def test_damage_detector_recognizes_small_off_center_bright_hole():
    from models.damage_detector import DamageMaskDetector

    gray = np.full((256, 256), 128, dtype=np.uint8)
    cv2.rectangle(gray, (12, 12), (27, 27), 255, -1)

    _, white_hole = DamageMaskDetector.detect(gray)

    assert white_hole[20, 20] > 0


@pytest.mark.parametrize("size", (1, 2))
def test_damage_detector_recognizes_tiny_bright_holes(size):
    from models.damage_detector import DamageMaskDetector

    gray = np.full((256, 256), 128, dtype=np.uint8)
    gray[100 : 100 + size, 100 : 100 + size] = 255

    _, white_hole = DamageMaskDetector.detect(gray)

    assert white_hole[100, 100] > 0


@pytest.mark.parametrize("angle", range(0, 180, 22))
def test_damage_detector_recognizes_dark_cracks_at_all_angles(angle):
    from models.damage_detector import DamageMaskDetector

    gray = np.full((256, 256), 128, dtype=np.uint8)
    radians = np.deg2rad(angle)
    start = (
        round(128 - 90 * np.cos(radians)),
        round(128 - 90 * np.sin(radians)),
    )
    end = (
        round(128 + 90 * np.cos(radians)),
        round(128 + 90 * np.sin(radians)),
    )
    cv2.line(gray, start, end, 20, 3)

    line_damage = DamageMaskDetector._line_damage(gray)

    assert line_damage[128, 128] > 0


def test_residual_bright_pixels_are_capped_below_white(tmp_path):
    from services.restoration_pipeline import _DamageRepairStage

    pixels = np.full((128, 128, 3), 128, dtype=np.uint8)
    pixels[40:88, 40:88] = 255
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[40:88, 40:88] = 255

    repaired = _DamageRepairStage._remove_residual_bright_pixels(
        Image.fromarray(pixels),
        mask,
    )

    assert np.max(np.asarray(repaired)[mask > 0]) <= 179


def test_damage_stage_uses_neural_repair_when_available(tmp_path):
    pipeline = RestorationPipeline(tmp_path)
    pipeline._stages["restore"] = StubStage("desenfoque")
    stage = pipeline._stages["inpaint"]
    stage.lama.model_path = tmp_path / "big-lama.pt"
    stage.lama.model_path.touch()
    stage.lama.restore = lambda image, mask: Image.fromarray(
        np.full((image.height, image.width, 3), 128, dtype=np.uint8)
    )
    pixels = np.full((256, 256, 3), 128, dtype=np.uint8)
    cv2.rectangle(pixels, (80, 80), (176, 176), (255, 255, 255), -1)

    output, results = pipeline.run(Image.fromarray(pixels), ["inpaint"])

    assert results[0].changed
    assert np.count_nonzero(np.max(np.asarray(output)[80:177, 80:177], axis=2) > 180) == 0


def test_damage_stage_uses_trained_inpainting_checkpoint(tmp_path):
    checkpoint_dir = tmp_path / "finetuned"
    checkpoint_dir.mkdir()
    model = InpaintingUNet(base_channels=4)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.fill_(10)
    torch.save(
        {"state_dict": model.state_dict(), "base_channels": 4},
        checkpoint_dir / "inpainting_unet.pth",
    )
    pipeline = RestorationPipeline(tmp_path / "pretrained")
    image = Image.new("RGB", (256, 256), "gray")
    pixels = np.asarray(image).copy()
    cv2.line(pixels, (20, 220), (235, 35), (230, 230, 230), 4)

    result = pipeline._stages["inpaint"].run(Image.fromarray(pixels))
    restored = np.asarray(result.image)

    assert result.changed
    assert tuple(restored[10, 10]) == tuple(pixels[10, 10])
    assert tuple(restored[128, 128]) == (255, 255, 255)


def test_pipeline_runs_selected_stages_in_required_order(tmp_path):
    pipeline = stub_pipeline(tmp_path)
    image = Image.new("RGB", (64, 64), "gray")

    output, results = pipeline.run(image, ["inpaint", "restore"])

    assert output.size == image.size
    assert [result.name for result in results] == [
        "desenfoque",
        "reparación",
        "desenfoque final",
    ]


def test_pipeline_runs_final_deblur_after_repairs(tmp_path):
    pipeline = stub_pipeline(tmp_path)
    image = Image.new("RGB", (64, 64), "gray")

    output, results = pipeline.run(
        image,
        ["restore", "inpaint", "colorize"],
    )

    assert output.size == image.size
    assert [result.name for result in results] == [
        "desenfoque",
        "reparación",
        "desenfoque final",
        "colorización",
    ]


def test_colorization_requires_compatible_weights(tmp_path):
    pipeline = RestorationPipeline(tmp_path)
    image = Image.new("RGB", (64, 64), "gray")

    with pytest.raises(FileNotFoundError, match="Faltan pesos de colorización"):
        pipeline.run(image, ["colorize"])


class _NeutralColorNet:
    """Fake Zhang network: records the input and predicts neutral (ab = 0) colour."""

    def __init__(self):
        self.inputs = {}

    def getLayerId(self, name):
        return 0

    def getLayer(self, layer_id):
        return type("Layer", (), {})()

    def setInput(self, blob, name=""):
        self.inputs[name] = blob

    def forward(self, name):
        return np.zeros((1, 2, 56, 56), dtype=np.float32)


def test_colorization_keeps_lightness_and_feeds_centred_l(tmp_path, monkeypatch):
    from services.restoration_pipeline import _ColorizationStage

    for filename in (
        "colorization_deploy_v1.prototxt",
        "colorization_release_v2.caffemodel",
    ):
        (tmp_path / filename).touch()
    np.save(tmp_path / "pts_in_hull.npy", np.zeros((313, 2), dtype=np.float32))
    net = _NeutralColorNet()
    monkeypatch.setattr(cv2.dnn, "readNetFromCaffe", lambda *args: net)

    gradient = np.tile(np.linspace(0, 255, 96, dtype=np.uint8), (64, 1))
    image = Image.fromarray(gradient).convert("RGB")

    result = _ColorizationStage(tmp_path).run(image)

    model_input = net.inputs[""]
    assert model_input.shape == (1, 1, 224, 224)
    assert -50.5 <= model_input.min() and model_input.max() <= 50.5
    assert model_input.max() - model_input.min() > 90
    output = np.asarray(result.image).astype(int)
    assert np.abs(output - np.asarray(image).astype(int)).max() <= 2


def test_complete_flow_contains_every_restoration_stage(tmp_path):
    pipeline = stub_pipeline(tmp_path)
    image = Image.new("RGB", (64, 64), "gray")

    output, results = pipeline.run(
        image,
        ["restore", "inpaint", "colorize"],
    )

    assert output.size == image.size
    assert [result.name for result in results] == [
        "desenfoque",
        "reparación",
        "desenfoque final",
        "colorización",
    ]


def test_pipeline_reports_progress_for_each_stage(tmp_path):
    pipeline = stub_pipeline(tmp_path)
    image = Image.new("RGB", (64, 64), "gray")
    progress = []

    output, results = pipeline.run(
        image,
        ["restore", "inpaint"],
        progress_callback=lambda task, value: progress.append((task, value)),
    )

    assert output.size == image.size
    assert progress == [
        ("restore", 1),
        ("restore", 33),
        ("inpaint", 33),
        ("inpaint", 67),
        ("restore", 67),
        ("restore", 100),
    ]
    assert [result.name for result in results] == [
        "desenfoque",
        "reparación",
        "desenfoque final",
    ]


def test_worker_emits_visible_progress_and_result(tmp_path, monkeypatch):
    class StubPipeline:
        def __init__(self, model_cache_dir):
            pass

        def run(self, image, tasks, progress_callback):
            progress_callback(tasks[0], 1)
            progress_callback(tasks[0], 100)
            return image, []

    monkeypatch.setattr("services.processing_worker.RestorationPipeline", StubPipeline)
    worker = ProcessingWorker(
        Image.new("RGB", (64, 64), "gray"),
        ["restore"],
        tmp_path,
    )
    progress = []
    statuses = []
    results = []

    worker.progress.connect(progress.append)
    worker.status.connect(statuses.append)
    worker.result_ready.connect(results.append)
    worker.run()

    assert progress[0] == 1
    assert progress[-1] == 100
    assert "Preparando imagen" in statuses
    assert statuses[-1] == "Procesamiento completado"
    assert results[0].size == (64, 64)

def test_tiled_inpainting_only_changes_masked_pixels_on_large_images(tmp_path):
    from services.restoration_pipeline import _DamageRepairStage

    model = InpaintingUNet(base_channels=4)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.fill_(10)
    checkpoint = tmp_path / "inpainting_unet.pth"
    torch.save({"state_dict": model.state_dict(), "base_channels": 4}, checkpoint)
    stage = _DamageRepairStage(checkpoint)
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 200, (900, 1000, 3), dtype=np.uint8)
    mask = np.zeros((900, 1000), dtype=np.uint8)
    cv2.line(mask, (0, 880), (990, 5), 255, 5)

    repaired = np.asarray(stage._repair_with_model(pixels, mask))

    assert np.array_equal(repaired[mask == 0], pixels[mask == 0])
    assert np.all(repaired[mask > 0] == 255)
