"""The task suite: questions (English and Japanese) with their gold SQL.

Tasks are data, not code. They live in the ``*.yaml`` files next to this module, one
file per schema, and are loaded through ``importlib.resources`` so an installed wheel
behaves exactly like a source checkout.

Each task is a mapping with exactly these keys::

    id              unique, e.g. "shop-001"
    schema_id       a registered schema
    difficulty_tag  one of DIFFICULTY_TAGS
    question_en     the question in English
    question_ja     the same question in natural Japanese
    gold_sql        the reference query (verifier-side secret)
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from typing import Any

import yaml

from toolwright_rl.envs.sql.schemas import SCHEMAS

LANGUAGES: tuple[str, ...] = ("en", "ja")
DIFFICULTY_TAGS: tuple[str, ...] = ("L1", "L2", "L3", "L4", "L5")
_FIELDS = frozenset({"id", "schema_id", "difficulty_tag", "question_en", "question_ja", "gold_sql"})


class TaskFormatError(ValueError):
    """A task file that does not follow the task format."""


@dataclass(frozen=True)
class Task:
    task_id: str
    schema_id: str
    difficulty_tag: str
    question_en: str
    question_ja: str
    gold_sql: str

    def question(self, lang: str) -> str:
        if lang == "en":
            return self.question_en
        if lang == "ja":
            return self.question_ja
        raise ValueError(f"unknown language {lang!r}; expected one of {LANGUAGES}")


def parse_tasks(text: str, source: str) -> list[Task]:
    """Parse one YAML document holding a list of tasks."""
    data = yaml.safe_load(text)
    if not isinstance(data, list):
        raise TaskFormatError(f"{source}: expected a list of tasks")
    tasks: list[Task] = []
    for position, entry in enumerate(data):
        where = f"{source}[{position}]"
        if not isinstance(entry, dict):
            raise TaskFormatError(f"{where}: expected a mapping")
        if set(entry) != _FIELDS:
            missing = sorted(_FIELDS - set(entry))
            extra = sorted(str(key) for key in set(entry) - _FIELDS)
            raise TaskFormatError(f"{where}: missing keys {missing}, unknown keys {extra}")
        values: dict[str, Any] = dict(entry)
        for key, value in values.items():
            if not isinstance(value, str) or not value.strip():
                raise TaskFormatError(f"{where}: {key!r} must be a non-empty string")
        if values["schema_id"] not in SCHEMAS:
            raise TaskFormatError(f"{where}: unknown schema_id {values['schema_id']!r}")
        if values["difficulty_tag"] not in DIFFICULTY_TAGS:
            raise TaskFormatError(
                f"{where}: difficulty_tag must be one of {DIFFICULTY_TAGS}, "
                f"got {values['difficulty_tag']!r}"
            )
        tasks.append(
            Task(
                task_id=values["id"].strip(),
                schema_id=values["schema_id"],
                difficulty_tag=values["difficulty_tag"],
                question_en=values["question_en"].strip(),
                question_ja=values["question_ja"].strip(),
                gold_sql=values["gold_sql"].strip(),
            )
        )
    return tasks


def load_tasks() -> tuple[Task, ...]:
    """Load the packaged task suite, in a stable order (file name, then file order)."""
    tasks: list[Task] = []
    package = resources.files(__name__)
    files = sorted(
        (entry for entry in package.iterdir() if entry.name.endswith(".yaml")),
        key=lambda entry: entry.name,
    )
    for entry in files:
        tasks.extend(parse_tasks(entry.read_text(encoding="utf-8"), entry.name))

    seen: set[str] = set()
    for task in tasks:
        if task.task_id in seen:
            raise TaskFormatError(f"duplicate task id {task.task_id!r}")
        seen.add(task.task_id)
    return tuple(tasks)
