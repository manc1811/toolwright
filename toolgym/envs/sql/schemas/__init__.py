"""Registry of the SQLite schemas tasks run against."""

from __future__ import annotations

from toolgym.envs.sql.schemas import shop, transit
from toolgym.envs.sql.schemas._spec import SchemaSpec

SCHEMAS: dict[str, SchemaSpec] = {spec.schema_id: spec for spec in (shop.SPEC, transit.SPEC)}

__all__ = ["SCHEMAS", "SchemaSpec"]
