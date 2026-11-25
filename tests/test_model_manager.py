from pathlib import Path

from models.model_manager import ModelManager


def test_models_are_registered_but_not_integrated():
    manager = ModelManager(Path("/tmp/models"))

    models = manager.list_models()

    assert {model.key for model in models} == {"deoldify", "codeformer", "realesrgan", "sd_inpainting"}
    assert all(model.integrated is False for model in models)
