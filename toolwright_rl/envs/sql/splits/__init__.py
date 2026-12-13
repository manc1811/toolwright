"""Frozen train/eval splits of the task suite.

A split is decided once, from a fixed seed, and then frozen as a JSON manifest next to
this module (``<version>.json``). The manifest records the task IDs on each side and a
SHA-256 hash of everything that defines the eval set: every eval task's content (both
questions, the gold SQL, schema and difficulty) and the data fingerprint of every schema
it uses. ``load_split`` recomputes that hash and refuses to return a split whose tasks
or data have drifted, so an eval number can only ever be computed on the frozen set.

Rules the split follows:

* Tasks are split by ID, so the English and Japanese versions of a task always land on
  the same side (otherwise the model trains on the translation of an eval question).
* Stratified by (schema, difficulty), so both sides have the same mix.
* Few-shot examples for any prompted baseline must come from the train side.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

from toolwright_rl.envs.sql.schemas import SCHEMAS
from toolwright_rl.envs.sql.tasks import Task, load_tasks

MANIFEST_FORMAT = 1


class SplitIntegrityError(RuntimeError):
    """The frozen split no longer matches the tasks or data it was frozen from."""


@dataclass(frozen=True)
class Split:
    version: str
    seed: int
    eval_fraction: float
    train: tuple[Task, ...]
    eval: tuple[Task, ...]
    eval_sha256: str
    train_sha256: str


def stratified_split(
    tasks: Sequence[Task], *, seed: int, eval_fraction: float
) -> tuple[list[str], list[str]]:
    """Return (train_ids, eval_ids). Deterministic for a given seed and task list.

    Each (schema, difficulty) stratum contributes floor(n * fraction) eval tasks; the
    remaining eval slots go to the strata with the largest fractional remainders, so
    the eval set has exactly round(N * fraction) tasks.
    """
    if not 0 < eval_fraction < 1:
        raise ValueError("eval_fraction must be between 0 and 1")
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for task in tasks:
        strata[(task.schema_id, task.difficulty_tag)].append(task.task_id)
    keys = sorted(strata)
    rng = random.Random(seed)
    for key in keys:
        strata[key].sort()
        rng.shuffle(strata[key])

    target = round(len(tasks) * eval_fraction)
    quota = {key: int(len(strata[key]) * eval_fraction) for key in keys}
    by_remainder = sorted(keys, key=lambda k: (-(len(strata[k]) * eval_fraction - quota[k]), k))
    for key in by_remainder[: target - sum(quota.values())]:
        quota[key] += 1

    eval_ids = sorted(i for key in keys for i in strata[key][: quota[key]])
    train_ids = sorted(i for key in keys for i in strata[key][quota[key] :])
    return train_ids, eval_ids


def content_hash(tasks: Sequence[Task]) -> str:
    """SHA-256 over the tasks' full content plus the data fingerprints of their schemas."""
    payload: dict[str, Any] = {
        "tasks": [
            {
                "id": t.task_id,
                "schema_id": t.schema_id,
                "difficulty_tag": t.difficulty_tag,
                "question_en": t.question_en,
                "question_ja": t.question_ja,
                "gold_sql": t.gold_sql,
            }
            for t in sorted(tasks, key=lambda t: t.task_id)
        ],
        "schema_digests": {
            sid: SCHEMAS[sid].digest for sid in sorted({t.schema_id for t in tasks})
        },
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def build_manifest(
    version: str, tasks: Sequence[Task], *, seed: int, eval_fraction: float
) -> dict[str, Any]:
    train_ids, eval_ids = stratified_split(tasks, seed=seed, eval_fraction=eval_fraction)
    by_id = {t.task_id: t for t in tasks}
    return {
        "format": MANIFEST_FORMAT,
        "version": version,
        "seed": seed,
        "eval_fraction": eval_fraction,
        "train": train_ids,
        "eval": eval_ids,
        "train_sha256": content_hash([by_id[i] for i in train_ids]),
        "eval_sha256": content_hash([by_id[i] for i in eval_ids]),
    }


def available_splits() -> list[str]:
    package = resources.files(__name__)
    return sorted(
        e.name.removesuffix(".json") for e in package.iterdir() if e.name.endswith(".json")
    )


def load_split(version: str, tasks: Sequence[Task] | None = None) -> Split:
    """Load a frozen split and verify it has not drifted. Raises ``SplitIntegrityError``."""
    entry = resources.files(__name__) / f"{version}.json"
    if not entry.is_file():
        raise ValueError(f"unknown split {version!r}; available: {available_splits()}")
    manifest = json.loads(entry.read_text(encoding="utf-8"))
    if manifest.get("format") != MANIFEST_FORMAT:
        raise SplitIntegrityError(f"split {version}: unsupported manifest format")

    by_id = {t.task_id: t for t in (tasks if tasks is not None else load_tasks())}
    missing = [i for i in manifest["train"] + manifest["eval"] if i not in by_id]
    if missing:
        raise SplitIntegrityError(f"split {version}: tasks no longer exist: {missing}")
    if set(manifest["train"]) & set(manifest["eval"]):
        raise SplitIntegrityError(f"split {version}: a task is on both sides")
    train = tuple(by_id[i] for i in manifest["train"])
    eval_ = tuple(by_id[i] for i in manifest["eval"])
    for side, side_tasks in (("eval", eval_), ("train", train)):
        actual = content_hash(side_tasks)
        if actual != manifest[f"{side}_sha256"]:
            raise SplitIntegrityError(
                f"split {version}: the {side} set has drifted since it was frozen "
                f"(expected sha256 {manifest[f'{side}_sha256']}, got {actual}). "
                "Frozen sets are never edited; freeze a new version instead."
            )
    return Split(
        version=version,
        seed=manifest["seed"],
        eval_fraction=manifest["eval_fraction"],
        train=train,
        eval=eval_,
        eval_sha256=manifest["eval_sha256"],
        train_sha256=manifest["train_sha256"],
    )
