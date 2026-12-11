"""Orchestration for configurable restoration flows."""

from dataclasses import dataclass, field
from typing import Iterable

from services.restoration_pipeline import PIPELINE_ORDER


TASK_NAMES = ("restore", "inpaint", "face_restore", "colorize")


@dataclass
class RestorationFlow:
    tasks: list[str] = field(default_factory=list)

    def validate(self) -> None:
        unknown = [task for task in self.tasks if task not in TASK_NAMES]
        if unknown:
            raise ValueError(f"Tareas desconocidas: {', '.join(unknown)}")

    def ordered_tasks(self) -> list[str]:
        self.validate()
        return [task for task in PIPELINE_ORDER if task in self.tasks]

    @classmethod
    def from_names(cls, names: Iterable[str]) -> "RestorationFlow":
        flow = cls(tasks=list(names))
        flow.validate()
        return flow
