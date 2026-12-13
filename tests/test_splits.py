"""The frozen train/eval split: deterministic, stratified, and unable to drift silently."""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from importlib import resources

import pytest

import toolwright_rl
from toolwright_rl.envs.sql.schemas import SCHEMAS
from toolwright_rl.envs.sql.splits import (
    SplitIntegrityError,
    build_manifest,
    content_hash,
    load_split,
    stratified_split,
)
from toolwright_rl.envs.sql.tasks import load_tasks

# Pinned here AND in the manifest: changing the eval set takes two deliberate edits.
FROZEN_VERSION = "v0.1-dev"
FROZEN_EVAL_SHA256 = "204caf2ec1cd6630fd7ac728f2a7cc4acd6d52074ab07bb359160674927ec68a"


def manifest() -> dict:
    entry = resources.files("toolwright_rl.envs.sql.splits") / f"{FROZEN_VERSION}.json"
    return json.loads(entry.read_text(encoding="utf-8"))


def test_frozen_eval_set_has_not_drifted() -> None:
    split = load_split(FROZEN_VERSION)
    assert split.eval_sha256 == FROZEN_EVAL_SHA256
    assert content_hash(split.eval) == FROZEN_EVAL_SHA256


def test_frozen_split_is_reproducible_from_its_seed() -> None:
    frozen = manifest()
    rebuilt = build_manifest(
        FROZEN_VERSION, load_tasks(), seed=frozen["seed"], eval_fraction=frozen["eval_fraction"]
    )
    assert rebuilt == frozen


def test_sides_are_disjoint_and_cover_the_suite() -> None:
    split = load_split(FROZEN_VERSION)
    train_ids = {t.task_id for t in split.train}
    eval_ids = {t.task_id for t in split.eval}
    assert not train_ids & eval_ids
    assert train_ids | eval_ids == {t.task_id for t in load_tasks()}
    assert (len(split.train), len(split.eval)) == (30, 20)


def test_every_stratum_is_split_in_proportion() -> None:
    split = load_split(FROZEN_VERSION)
    total = Counter((t.schema_id, t.difficulty_tag) for t in load_tasks())
    held_out = Counter((t.schema_id, t.difficulty_tag) for t in split.eval)
    for stratum, n in total.items():
        assert int(n * 0.4) <= held_out[stratum] <= int(n * 0.4) + 1, stratum


def test_split_is_deterministic_and_seed_dependent() -> None:
    tasks = load_tasks()
    first = stratified_split(tasks, seed=7, eval_fraction=0.4)
    assert first == stratified_split(tasks, seed=7, eval_fraction=0.4)
    assert first != stratified_split(tasks, seed=8, eval_fraction=0.4)


def test_editing_an_eval_task_is_detected() -> None:
    tasks = list(load_tasks())
    eval_id = manifest()["eval"][0]
    edited = [
        dataclasses.replace(t, question_en=t.question_en + " ") if t.task_id == eval_id else t
        for t in tasks
    ]
    with pytest.raises(SplitIntegrityError, match="eval set has drifted"):
        load_split(FROZEN_VERSION, tasks=edited)


def test_a_change_in_the_generated_data_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = SCHEMAS["shop"]
    monkeypatch.setitem(SCHEMAS, "shop", dataclasses.replace(spec, digest="0" * 64))
    with pytest.raises(SplitIntegrityError, match="drifted"):
        load_split(FROZEN_VERSION)


def test_removing_a_task_is_detected() -> None:
    eval_id = manifest()["eval"][0]
    remaining = [t for t in load_tasks() if t.task_id != eval_id]
    with pytest.raises(SplitIntegrityError, match="no longer exist"):
        load_split(FROZEN_VERSION, tasks=remaining)


def test_split_is_exported_at_top_level() -> None:
    assert toolwright_rl.load_split(FROZEN_VERSION).eval_sha256 == FROZEN_EVAL_SHA256
