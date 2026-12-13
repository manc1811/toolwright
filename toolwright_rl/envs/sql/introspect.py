"""Read a database's structure for the ``inspect_schema`` tool.

Structure is read once, through a plain connection, when the environment opens a
schema. The policy never gets this connection: it reaches the structure only through
``inspect_schema``, and the executor denies reads of SQLite's internal tables so there
is exactly one channel for schema information.

A table is shown as its ``CREATE TABLE`` statement: compact, familiar to language
models, and it carries types, keys and nullability. No sample rows are shown;
discovering what values a column holds takes a query.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

from toolwright_rl.envs.sql.database import user_tables


@dataclass(frozen=True)
class TableInfo:
    name: str
    ddl: str


def read_structure(db_path: Path) -> tuple[TableInfo, ...]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables: list[TableInfo] = []
        for table in user_tables(conn):
            row = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
            ).fetchone()
            tables.append(TableInfo(name=table, ddl=f"{str(row[0]).strip()};"))
        return tuple(tables)
    finally:
        conn.close()


def format_table_list(tables: tuple[TableInfo, ...]) -> str:
    return "Tables: " + ", ".join(table.name for table in tables)


def format_table(table: TableInfo) -> str:
    return table.ddl
