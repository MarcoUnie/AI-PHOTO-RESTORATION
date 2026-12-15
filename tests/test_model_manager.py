from pathlib import Path

from models.model_manager import ModelManager


def test_models_report_installed_weights(tmp_path):
    deoldify_models = tmp_path / "deoldify" / "models"
    deoldify_models.mkdir(parents=True)
    (deoldify_models / "ColorizeStable_gen.pth").touch()
    (tmp_path / "realesrgan").mkdir()
    (tmp_path / "realesrgan" / "RealESRGAN_x4plus.pth").touch()
    manager = ModelManager(tmp_path)

    models = manager.list_models()

    assert {model.key for model in models} == {
        "realesrgan",
        "colorization",
        "inpaint",
    }
    assert all(model.integrated for model in models)


def test_missing_model_weights_are_reported(tmp_path):
    manager = ModelManager(Path("/tmp/models"))

    models = manager.list_models()

    assert {model.key for model in models} == {
        "realesrgan",
        "colorization",
        "inpaint",
    }
    assert [model.integrated for model in models] == [False, False, True]


def test_colorization_model_info_reports_deoldify_stable(tmp_path):
    models_dir = tmp_path / "deoldify" / "models"
    models_dir.mkdir(parents=True)
    (models_dir / "ColorizeStable_gen.pth").touch()

    colorizer = ModelManager(tmp_path).get_info("colorization")

    assert colorizer.name == "DeOldify Stable"
    assert colorizer.weights_dir == tmp_path / "deoldify"
    assert colorizer.integrated
