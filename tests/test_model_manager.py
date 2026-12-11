from pathlib import Path

from models.model_manager import ModelManager


def test_models_report_installed_weights(tmp_path):
    colorization = tmp_path / "colorization"
    colorization.mkdir()
    for filename in (
        "colorization_deploy_v1.prototxt",
        "colorization_release_v2.caffemodel",
        "pts_in_hull.npy",
    ):
        (colorization / filename).touch()
    (tmp_path / "realesrgan").mkdir()
    (tmp_path / "realesrgan" / "RealESRGAN_x4plus.pth").touch()
    (tmp_path / "gfpgan").mkdir()
    (tmp_path / "gfpgan" / "GFPGANv1.4.pth").touch()

    manager = ModelManager(tmp_path)

    models = manager.list_models()

    assert {model.key for model in models} == {
        "realesrgan",
        "gfpgan",
        "colorization",
        "inpaint",
    }
    assert all(model.integrated for model in models)


def test_missing_model_weights_are_reported(tmp_path):
    manager = ModelManager(Path("/tmp/models"))

    models = manager.list_models()

    assert {model.key for model in models} == {
        "realesrgan",
        "gfpgan",
        "colorization",
        "inpaint",
    }
    assert [model.integrated for model in models] == [False, False, False, True]
