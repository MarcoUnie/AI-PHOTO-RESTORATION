"""Orchestration for configurable restoration flows."""

from dataclasses import dataclass, field
from typing import Iterable


TASK_NAMES = (
    "restore",
    "colorize",
    "face_restore",
    "super_resolution",
    "inpaint",
)


@dataclass
class RestorationFlow:
    tasks: list[str] = field(default_factory=list)

    def validate(self) -> None:
        unknown = [task for task in self.tasks if task not in TASK_NAMES]
        if unknown:
            raise ValueError(f"Tareas desconocidas: {', '.join(unknown)}")

    @classmethod
    def from_names(cls, names: Iterable[str]) -> "RestorationFlow":
        flow = cls(tasks=list(names))
        flow.validate()
        return flow
