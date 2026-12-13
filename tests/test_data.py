"""Determinism of generated data, and the properties tasks rely on."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from toolwright_rl.envs.sql.database import (
    DataIntegrityError,
    build_database,
    ensure_database,
    logical_digest,
)
from toolwright_rl.envs.sql.datagen import DetRandom
from toolwright_rl.envs.sql.introspect import read_structure
from toolwright_rl.envs.sql.schemas import SCHEMAS, SchemaSpec


def query(path: Path, sql: str) -> list[tuple]:
    conn = sqlite3.connect(path)
    try:
        return conn.execute(sql).fetchall()
    finally:
        conn.close()


# --- the random source ----------------------------------------------------------------


def test_det_random_reference_values() -> None:
    """Pinned outputs. A change here means generated data changed on this platform."""
    rng = DetRandom(12345)
    assert [rng.randint(1, 1000) for _ in range(8)] == [417, 11, 826, 299, 369, 194, 567, 162]
    assert [round(rng.random(), 12) for _ in range(3)] == [
        0.124266884284,
        0.43293626801,
        0.562078488076,
    ]
    items = list(range(10))
    rng.shuffle(items)
    assert items == [7, 5, 3, 9, 8, 0, 6, 2, 4, 1]
    assert rng.sample(list("abcdefgh"), 4) == ["e", "d", "h", "g"]
    assert rng.weighted_choice(["a", "b", "c"], [1, 5, 2]) == "b"
    assert rng.bell_int(0, 100) == 61
    assert rng.choice([10, 20, 30]) == 30
    assert rng.chance(0.5) is True


def test_det_random_bounds() -> None:
    rng = DetRandom(7)
    values = [rng.randint(3, 5) for _ in range(500)]
    assert set(values) == {3, 4, 5}
    assert {rng.bell_int(0, 2) for _ in range(500)} == {0, 1, 2}
    assert {rng.weighted_choice("ab", [0, 3]) for _ in range(50)} == {"b"}
    with pytest.raises(ValueError, match="high < low"):
        rng.randint(2, 1)
    with pytest.raises(ValueError, match="sample larger"):
        rng.sample([1], 2)


# --- pinned data ----------------------------------------------------------------------


@pytest.mark.parametrize("schema_id", sorted(SCHEMAS))
def test_generated_data_matches_its_pinned_digest(schema_id: str, cache_dir: Path) -> None:
    path = ensure_database(SCHEMAS[schema_id], cache_dir)
    conn = sqlite3.connect(path)
    try:
        assert logical_digest(conn) == SCHEMAS[schema_id].digest
    finally:
        conn.close()
    assert ensure_database(SCHEMAS[schema_id], cache_dir) == path


@pytest.mark.parametrize("schema_id", sorted(SCHEMAS))
def test_two_builds_are_identical(schema_id: str, tmp_path: Path) -> None:
    first = build_database(SCHEMAS[schema_id], tmp_path / "a.sqlite")
    second = build_database(SCHEMAS[schema_id], tmp_path / "b.sqlite")
    assert first == second == SCHEMAS[schema_id].digest


def test_a_generator_that_drifts_is_rejected(tmp_path: Path) -> None:
    real = SCHEMAS["transit"]
    drifted = SchemaSpec(real.schema_id, real.ddl, real.populate, real.seed + 1, real.digest)
    with pytest.raises(DataIntegrityError, match="digest"):
        ensure_database(drifted, tmp_path)
    assert not list(tmp_path.glob("*.sqlite"))
    assert not list(tmp_path.glob(".*building"))


def test_structure_is_shown_as_ddl(cache_dir: Path) -> None:
    tables = read_structure(ensure_database(SCHEMAS["shop"], cache_dir))
    assert [t.name for t in tables] == [
        "categories", "coupons", "customers", "order_items", "orders", "prefectures",
        "products", "reviews",
    ]  # fmt: skip
    customers = next(t for t in tables if t.name == "customers")
    assert customers.ddl.startswith("CREATE TABLE customers (")
    assert "pref_code INTEGER NOT NULL REFERENCES prefectures(pref_code)" in customers.ddl
    assert customers.ddl.endswith(");")


# --- data volume and the traps tasks depend on ----------------------------------------


@pytest.fixture(scope="module")
def shop(cache_dir: Path) -> Path:
    return ensure_database(SCHEMAS["shop"], cache_dir)


@pytest.fixture(scope="module")
def transit(cache_dir: Path) -> Path:
    return ensure_database(SCHEMAS["transit"], cache_dir)


def total_rows(path: Path) -> int:
    tables = [row[0] for row in query(path, "SELECT name FROM sqlite_master WHERE type='table'")]
    return sum(query(path, f"SELECT COUNT(*) FROM {table}")[0][0] for table in tables)


def test_data_volume_is_in_the_planned_range(shop: Path, transit: Path) -> None:
    for path in (shop, transit):
        assert 1_000 <= total_rows(path) <= 100_000


def test_shop_traps_are_present_in_the_data(shop: Path) -> None:
    def one(sql: str) -> int:
        return int(query(shop, sql)[0][0])

    # two prices
    lines = one("SELECT COUNT(*) FROM order_items")
    differing = one(
        "SELECT COUNT(*) FROM order_items oi JOIN products p USING (product_id) "
        "WHERE oi.unit_price <> p.list_price"
    )
    assert 0.2 < differing / lines < 0.4
    # status filter
    assert {row[0] for row in query(shop, "SELECT DISTINCT status FROM orders")} == {
        "paid", "shipped", "delivered", "cancelled", "returned",
    }  # fmt: skip
    # soft delete
    assert 200 < one("SELECT COUNT(*) FROM customers WHERE withdrawn_at IS NOT NULL") < 400
    # two prefecture links
    assert one(
        "SELECT COUNT(*) FROM orders o JOIN customers c USING (customer_id) "
        "WHERE o.ship_pref_code <> c.pref_code"
    ) > 2000  # fmt: skip
    # names are not keys
    assert one(
        "SELECT COUNT(*) FROM (SELECT full_name FROM customers GROUP BY 1 HAVING COUNT(*) > 1)"
    ) > 100  # fmt: skip
    assert one("SELECT COUNT(*) FROM (SELECT name FROM products GROUP BY 1 HAVING COUNT(*) > 1)")
    # the filter in "most expensive product still on sale" is load-bearing
    assert one("SELECT MAX(list_price) FROM products") > one(
        "SELECT MAX(list_price) FROM products WHERE is_discontinued = 0"
    )
    # every order has at least one line; dates are text with a time part
    assert one(
        "SELECT COUNT(*) FROM orders o WHERE NOT EXISTS "
        "(SELECT 1 FROM order_items oi WHERE oi.order_id = o.order_id)"
    ) == 0  # fmt: skip
    assert one("SELECT COUNT(*) FROM orders WHERE length(ordered_at) <> 19") == 0
    # nobody orders before registering, and money is integer yen
    assert one(
        "SELECT COUNT(*) FROM orders o JOIN customers c USING (customer_id) "
        "WHERE substr(o.ordered_at, 1, 10) < c.registered_on"
    ) == 0  # fmt: skip
    assert one("SELECT COUNT(*) FROM order_items WHERE typeof(unit_price) <> 'integer'") == 0


def test_transit_traps_are_present_in_the_data(transit: Path) -> None:
    def one(sql: str) -> int:
        return int(query(transit, sql)[0][0])

    # bridge + interchanges: rows outnumber stations, every station is on a line
    assert one("SELECT COUNT(*) FROM line_stations") == 1300
    assert one("SELECT COUNT(DISTINCT station_id) FROM line_stations") == 900
    assert one(
        "SELECT COUNT(*) FROM (SELECT station_id FROM line_stations GROUP BY 1 HAVING COUNT(*) > 1)"
    ) > 200  # fmt: skip
    # seq is a gapless 1..n per line and distance grows with it
    assert one(
        "SELECT COUNT(*) FROM (SELECT line_id FROM line_stations GROUP BY line_id "
        "HAVING MIN(seq) <> 1 OR MAX(seq) <> COUNT(*))"
    ) == 0  # fmt: skip
    assert one(
        "SELECT COUNT(*) FROM line_stations a JOIN line_stations b "
        "ON a.line_id = b.line_id AND b.seq = a.seq + 1 WHERE b.distance_m <= a.distance_m"
    ) == 0  # fmt: skip
    # duplicate station names always sit in different prefectures
    assert one(
        "SELECT COUNT(*) FROM (SELECT name_ja FROM stations GROUP BY 1 HAVING COUNT(*) > 1)"
    ) > 20  # fmt: skip
    assert one(
        "SELECT COUNT(*) FROM stations a JOIN stations b ON a.name_ja = b.name_ja "
        "AND a.station_id < b.station_id AND a.pref_code = b.pref_code"
    ) == 0  # fmt: skip
    # two soft-delete conventions
    assert one("SELECT COUNT(*) FROM lines WHERE is_active = 0") == 6
    assert one("SELECT COUNT(*) FROM stations WHERE closed_on IS NOT NULL") > 30
    # line names are unique; line-wide delays have no station
    assert one("SELECT COUNT(DISTINCT name_ja) FROM lines") == 60
    assert 1500 < one("SELECT COUNT(*) FROM delays WHERE station_id IS NULL") < 2500
    # a delay's station is always on the delay's line
    assert one(
        "SELECT COUNT(*) FROM delays d WHERE d.station_id IS NOT NULL AND NOT EXISTS "
        "(SELECT 1 FROM line_stations ls WHERE ls.line_id = d.line_id "
        "AND ls.station_id = d.station_id)"
    ) == 0  # fmt: skip
    # closed stations stop reporting boardings; inactive lines run no services
    assert one(
        "SELECT COUNT(*) FROM station_monthly_boardings b JOIN stations s USING (station_id) "
        "WHERE s.closed_on IS NOT NULL AND b.year_month || '-01' >= s.closed_on"
    ) == 0  # fmt: skip
    assert one(
        "SELECT COUNT(*) FROM services sv JOIN lines l USING (line_id) WHERE l.is_active = 0"
    ) == 0  # fmt: skip
    # fare bands cover every distance exactly once per operator
    assert one(
        "SELECT COUNT(*) FROM fares a JOIN fares b ON a.operator_id = b.operator_id "
        "AND a.min_m < b.min_m AND a.max_m >= b.min_m"
    ) == 0  # fmt: skip
