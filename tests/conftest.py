from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from toolwright_rl.envs.sql.executor import ExecutorLimits, SqlExecutor


@pytest.fixture(scope="session")
def cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One database cache for the whole test session (schemas are built once)."""
    return tmp_path_factory.mktemp("toolwright_rl-cache")


@pytest.fixture
def toy_db(tmp_path: Path) -> Path:
    """A small hand-built database for sandbox tests, independent of the real schemas."""
    path = tmp_path / "toy.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT NOT NULL, price REAL);
        CREATE TABLE sale (
            id INTEGER PRIMARY KEY,
            item_id INTEGER NOT NULL REFERENCES item(id),
            qty INTEGER NOT NULL
        );
        """
    )
    conn.executemany(
        "INSERT INTO item VALUES (?, ?, ?)",
        [(i, f"item-{i}", None if i % 7 == 0 else i * 1.5) for i in range(1, 501)],
    )
    conn.executemany(
        "INSERT INTO sale VALUES (?, ?, ?)",
        [(i, (i % 500) + 1, i % 13) for i in range(1, 5001)],
    )
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def toy_executor(toy_db: Path) -> Iterator[SqlExecutor]:
    executor = SqlExecutor(toy_db, ExecutorLimits(max_rows=5))
    yield executor
    executor.close()
