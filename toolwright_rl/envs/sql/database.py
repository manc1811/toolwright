"""Build, fingerprint and locate the deterministic SQLite database of a schema.

Databases are generated from a seed on first use and cached on disk. Each schema pins
the fingerprint ("logical digest") its generator must produce; a build that yields any
other fingerprint is rejected. That pin is what turns "the data is deterministic" from
a convention into something that fails loudly on a new platform or Python version.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path

from toolwright_rl.envs.sql.datagen import DetRandom
from toolwright_rl.envs.sql.schemas import SCHEMAS, SchemaSpec


class DataIntegrityError(RuntimeError):
    """The generated data does not match the schema's pinned fingerprint."""


def default_cache_dir() -> Path:
    override = os.environ.get("TOOLWRIGHT_CACHE_DIR")
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "toolwright"


def user_tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [str(row[0]) for row in rows]


def logical_digest(conn: sqlite3.Connection) -> str:
    """SHA-256 over every table's definition and rows, independent of file layout."""
    hasher = hashlib.sha256()
    for table in user_tables(conn):
        ddl = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
        ).fetchone()[0]
        hasher.update(f"T:{table}\n{ddl}\n".encode())
        for row in conn.execute(f'SELECT * FROM "{table}" ORDER BY rowid'):
            hasher.update(json.dumps(list(row), separators=(",", ":")).encode())
            hasher.update(b"\n")
    return hasher.hexdigest()


def build_database(spec: SchemaSpec, path: Path) -> str:
    """Generate the schema's database at ``path`` and return its logical digest."""
    if path.exists():
        raise FileExistsError(path)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(spec.ddl)
        spec.populate(conn, DetRandom(spec.seed))
        conn.commit()
        return logical_digest(conn)
    finally:
        conn.close()


def ensure_database(spec: SchemaSpec, cache_dir: Path | None = None) -> Path:
    """Return the cached database for ``spec``, building and verifying it if needed."""
    directory = cache_dir or default_cache_dir()
    path = directory / f"{spec.schema_id}-{spec.digest[:16]}.sqlite"
    if path.exists():
        return path

    directory.mkdir(parents=True, exist_ok=True)
    scratch = directory / f".{spec.schema_id}-{os.getpid()}.building"
    scratch.unlink(missing_ok=True)
    try:
        digest = build_database(spec, scratch)
        if digest != spec.digest:
            raise DataIntegrityError(
                f"schema {spec.schema_id!r}: generated data has digest {digest}, "
                f"expected {spec.digest}. The generator is not deterministic on this "
                "platform, or it changed without the pinned digest being updated."
            )
        os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)
    return path


def _main() -> int:
    """Print the digest each generator produces (used to update the pins)."""
    import tempfile

    status = 0
    with tempfile.TemporaryDirectory() as tmp:
        for schema_id, spec in sorted(SCHEMAS.items()):
            digest = build_database(spec, Path(tmp) / f"{schema_id}.sqlite")
            mark = "ok" if digest == spec.digest else "MISMATCH"
            if mark != "ok":
                status = 1
            print(f"{schema_id}: {digest} [{mark}]")
    return status


if __name__ == "__main__":
    sys.exit(_main())
