"""Persistent application settings."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json

from config.paths import (
    DEFAULT_DATASETS_DIR,
    DEFAULT_EXPORT_DIR,
    DEFAULT_MODEL_CACHE_DIR,
)


@dataclass
class Settings:
    datasets_dir: Path = DEFAULT_DATASETS_DIR
    model_cache_dir: Path = DEFAULT_MODEL_CACHE_DIR
    export_dir: Path = DEFAULT_EXPORT_DIR
    device: str = "auto"
    train_split: float = 0.80
    validation_split: float = 0.0
    test_split: float = 0.20
    split_seed: int = 42

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or (Path.home() / ".ai_photo_restoration" / "settings.json")
        if not path.exists():
            return cls()
        try:
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                datasets_dir=Path(data.get("datasets_dir", DEFAULT_DATASETS_DIR)),
                model_cache_dir=Path(data.get("model_cache_dir", DEFAULT_MODEL_CACHE_DIR)),
                export_dir=Path(data.get("export_dir", DEFAULT_EXPORT_DIR)),
                device=data.get("device", "auto"),
                train_split=float(data.get("train_split", 0.80)),
                validation_split=float(data.get("validation_split", 0.0)),
                test_split=float(data.get("test_split", 0.20)),
                split_seed=int(data.get("split_seed", 42)),
            )
        except (OSError, json.JSONDecodeError, ValueError):
            return cls()

    def save(self, path: Path | None = None) -> None:
        path = path or (Path.home() / ".ai_photo_restoration" / "settings.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "datasets_dir": str(self.datasets_dir),
            "model_cache_dir": str(self.model_cache_dir),
            "export_dir": str(self.export_dir),
            "device": self.device,
            "train_split": self.train_split,
            "validation_split": self.validation_split,
            "test_split": self.test_split,
            "split_seed": self.split_seed,
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
