"""The description of one schema: its tables, its data generator, and its data pin."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass

from toolwright_rl.envs.sql.datagen import DetRandom


@dataclass(frozen=True)
class SchemaSpec:
    schema_id: str
    ddl: str
    populate: Callable[[sqlite3.Connection, DetRandom], None]
    seed: int
    digest: str
    """Logical digest the generator must produce (see ``database.logical_digest``)."""
