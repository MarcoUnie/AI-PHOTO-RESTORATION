from PIL import Image
import cv2
import numpy as np
import pytest

from core.image_analyzer import ImageAnalyzer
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
        "face_restore": StubStage("caras"),
        "colorize": StubStage("colorización"),
    }
    return pipeline


def test_flow_always_uses_required_model_order():
    flow = RestorationFlow.from_names(["colorize", "face_restore", "inpaint", "restore"])

    assert flow.ordered_tasks() == ["restore", "inpaint", "face_restore", "colorize"]


def test_analyzer_crops_photo_from_scan():
    scan = Image.new("RGB", (200, 160), "white")
    photo = Image.new("RGB", (100, 80), "navy")
    scan.paste(photo, (50, 40))

    analysis = ImageAnalyzer.analyze(scan)

    assert analysis.cropped
    assert analysis.image.size == (100, 80)
    assert analysis.region == (50, 40, 100, 80)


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


def test_pipeline_runs_selected_stages_in_required_order(tmp_path):
    pipeline = stub_pipeline(tmp_path)
    image = Image.new("RGB", (64, 64), "gray")

    output, results = pipeline.run(image, ["face_restore", "inpaint", "restore"])

    assert output.size == image.size
    assert [result.name for result in results] == [
        "desenfoque",
        "reparación",
        "caras",
        "desenfoque final",
    ]


def test_pipeline_runs_final_deblur_after_repairs(tmp_path):
    pipeline = stub_pipeline(tmp_path)
    image = Image.new("RGB", (64, 64), "gray")

    output, results = pipeline.run(
        image,
        ["restore", "inpaint", "face_restore", "colorize"],
    )

    assert output.size == image.size
    assert [result.name for result in results] == [
        "desenfoque",
        "reparación",
        "caras",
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
        ["restore", "inpaint", "face_restore", "colorize"],
    )

    assert output.size == image.size
    assert [result.name for result in results] == [
        "desenfoque",
        "reparación",
        "caras",
        "desenfoque final",
        "colorización",
    ]


def test_pipeline_reports_progress_for_each_stage(tmp_path):
    pipeline = stub_pipeline(tmp_path)
    image = Image.new("RGB", (64, 64), "gray")
    progress = []

    output, results = pipeline.run(
        image,
        ["restore", "face_restore"],
        progress_callback=lambda task, value: progress.append((task, value)),
    )

    assert output.size == image.size
    assert progress == [
        ("restore", 1),
        ("restore", 33),
        ("face_restore", 33),
        ("face_restore", 67),
        ("restore", 67),
        ("restore", 100),
    ]
    assert [result.name for result in results] == [
        "desenfoque",
        "caras",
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
    assert "Analizando imagen" in statuses
    assert statuses[-1] == "Procesamiento completado"
    assert results[0].size == (64, 64)