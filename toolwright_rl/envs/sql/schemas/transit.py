"""``transit``: a fictional regional rail network (invented operators, lines, stations).

Where ``shop`` is familiar, this schema is built so priors help little:

* stations relate to lines only through the ordered bridge ``line_stations``
  (``seq`` is the position along the line, ``distance_m`` metres from its origin);
* interchange stations sit on several lines, so counting needs DISTINCT;
* station names are not keys: some repeat in different prefectures;
* two "no longer in use" conventions: ``stations.closed_on IS NOT NULL`` and
  ``lines.is_active = 0``;
* three date shapes: ``opened_year`` (integer), ``opened_on`` (text date) and
  ``year_month`` (text month);
* three scripts per name (kanji, kana, romaji), and categorical values stored in
  Japanese (``delays.cause``, ``services.direction``) whatever the question language;
* ``delays.station_id`` is NULL for line-wide delays;
* ``services`` has one row per day type, so train counts double unless filtered;
* ``prefectures(code, name)`` is named differently from ``shop.prefectures``.

Station names are generated from place-name morphemes. Some coincide with real place
names; the network, and every fact a task asks about, is invented.
"""

from __future__ import annotations

import sqlite3
from bisect import bisect_left
from datetime import date
from itertools import accumulate

from toolwright_rl.envs.sql.datagen import DetRandom
from toolwright_rl.envs.sql.schemas._japan import PREFECTURES
from toolwright_rl.envs.sql.schemas._spec import SchemaSpec

DDL = """
CREATE TABLE prefectures (
    code INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE operators (
    operator_id INTEGER PRIMARY KEY,
    name_ja TEXT NOT NULL,
    name_en TEXT NOT NULL,
    kind TEXT NOT NULL
);
CREATE TABLE lines (
    line_id INTEGER PRIMARY KEY,
    operator_id INTEGER NOT NULL REFERENCES operators(operator_id),
    name_ja TEXT NOT NULL,
    name_en TEXT NOT NULL,
    opened_year INTEGER NOT NULL,
    is_active INTEGER NOT NULL
);
CREATE TABLE stations (
    station_id INTEGER PRIMARY KEY,
    name_ja TEXT NOT NULL,
    name_kana TEXT NOT NULL,
    name_en TEXT NOT NULL,
    pref_code INTEGER NOT NULL REFERENCES prefectures(code),
    opened_on TEXT NOT NULL,
    closed_on TEXT,
    is_unmanned INTEGER NOT NULL
);
CREATE TABLE line_stations (
    line_id INTEGER NOT NULL REFERENCES lines(line_id),
    station_id INTEGER NOT NULL REFERENCES stations(station_id),
    seq INTEGER NOT NULL,
    distance_m INTEGER NOT NULL,
    PRIMARY KEY (line_id, station_id)
);
CREATE TABLE services (
    service_id INTEGER PRIMARY KEY,
    line_id INTEGER NOT NULL REFERENCES lines(line_id),
    service_type TEXT NOT NULL,
    direction TEXT NOT NULL,
    day_type TEXT NOT NULL,
    trains_per_day INTEGER NOT NULL
);
CREATE TABLE station_monthly_boardings (
    station_id INTEGER NOT NULL REFERENCES stations(station_id),
    year_month TEXT NOT NULL,
    boardings INTEGER NOT NULL,
    PRIMARY KEY (station_id, year_month)
);
CREATE TABLE delays (
    delay_id INTEGER PRIMARY KEY,
    line_id INTEGER NOT NULL REFERENCES lines(line_id),
    station_id INTEGER REFERENCES stations(station_id),
    occurred_on TEXT NOT NULL,
    cause TEXT NOT NULL,
    delay_minutes INTEGER NOT NULL
);
CREATE TABLE fares (
    operator_id INTEGER NOT NULL REFERENCES operators(operator_id),
    min_m INTEGER NOT NULL,
    max_m INTEGER NOT NULL,
    fare_yen INTEGER NOT NULL,
    PRIMARY KEY (operator_id, min_m)
);
CREATE INDEX idx_line_stations_station ON line_stations(station_id);
CREATE INDEX idx_delays_line ON delays(line_id);
"""

N_STATIONS = 900
N_DUPLICATE_NAMES = 36
LINES_PER_OPERATOR = 5
N_INACTIVE_LINES = 6
N_INTERCHANGE_ROWS = 400
N_DELAYS = 8000

# (name_ja, name_en, kind, home prefecture codes)
OPERATORS: tuple[tuple[str, str, str, tuple[int, ...]], ...] = (
    ("みなと電鉄", "Minato Electric Railway", "major_private", (13, 14)),
    ("あおば急行", "Aoba Express Railway", "major_private", (11, 13)),
    ("北星鉄道", "Hokusei Railway", "regional_private", (1,)),
    ("東雲電気鉄道", "Shinonome Electric Railway", "major_private", (27, 28)),
    ("青嶺高原鉄道", "Aomine Highland Railway", "third_sector", (20, 19)),
    ("潮見市交通局", "Shiomi City Transportation Bureau", "municipal", (23,)),
    ("桜川市営地下鉄", "Sakuragawa Municipal Subway", "municipal", (40,)),
    ("八雲臨海鉄道", "Yakumo Coastal Railway", "third_sector", (22, 23)),
    ("千歳川鉄道", "Chitosegawa Railway", "regional_private", (4, 7)),
    ("西峰電車", "Nishimine Electric Railway", "regional_private", (34, 33)),
    ("白波海岸鉄道", "Shiranami Coast Railway", "third_sector", (30, 24)),
    ("中央高速鉄道", "Chuo Rapid Railway", "major_private", (26, 27, 25)),
)

# Place-name morphemes: (kanji, katakana, romaji).
NAME_HEADS: tuple[tuple[str, str, str], ...] = (
    ("青", "アオ", "ao"), ("赤", "アカ", "aka"), ("白", "シロ", "shiro"), ("黒", "クロ", "kuro"),
    ("緑", "ミドリ", "midori"), ("桜", "サクラ", "sakura"), ("梅", "ウメ", "ume"),
    ("松", "マツ", "matsu"), ("竹", "タケ", "take"), ("杉", "スギ", "sugi"),
    ("柳", "ヤナギ", "yanagi"), ("藤", "フジ", "fuji"), ("菊", "キク", "kiku"),
    ("鶴", "ツル", "tsuru"), ("亀", "カメ", "kame"), ("鷹", "タカ", "taka"),
    ("鹿", "シカ", "shika"), ("熊", "クマ", "kuma"), ("星", "ホシ", "hoshi"),
    ("月", "ツキ", "tsuki"), ("雲", "クモ", "kumo"), ("風", "カゼ", "kaze"),
    ("霧", "キリ", "kiri"), ("雪", "ユキ", "yuki"), ("朝", "アサ", "asa"),
    ("夕", "ユウ", "yu"), ("春", "ハル", "haru"), ("夏", "ナツ", "natsu"),
    ("秋", "アキ", "aki"), ("冬", "フユ", "fuyu"), ("金", "カネ", "kane"),
    ("銀", "ギン", "gin"), ("玉", "タマ", "tama"), ("宝", "タカラ", "takara"),
    ("富", "トミ", "tomi"), ("福", "フク", "fuku"), ("栄", "サカエ", "sakae"),
    ("泉", "イズミ", "izumi"), ("浜", "ハマ", "hama"), ("稲", "イナ", "ina"),
)  # fmt: skip

NAME_TAILS: tuple[tuple[str, str, str], ...] = (
    ("川", "カワ", "kawa"), ("山", "ヤマ", "yama"), ("田", "ダ", "da"), ("野", "ノ", "no"),
    ("原", "ハラ", "hara"), ("島", "シマ", "shima"), ("崎", "ザキ", "zaki"),
    ("谷", "タニ", "tani"), ("沢", "サワ", "sawa"), ("浦", "ウラ", "ura"),
    ("橋", "バシ", "bashi"), ("森", "モリ", "mori"), ("岡", "オカ", "oka"),
    ("台", "ダイ", "dai"), ("町", "マチ", "machi"), ("池", "イケ", "ike"),
    ("井", "イ", "i"), ("木", "キ", "ki"), ("口", "グチ", "guchi"), ("坂", "サカ", "saka"),
    ("塚", "ヅカ", "zuka"), ("里", "サト", "sato"), ("宮", "ミヤ", "miya"),
    ("瀬", "セ", "se"), ("津", "ツ", "tsu"),
)  # fmt: skip

SERVICE_TYPES: tuple[tuple[str, int, tuple[int, int]], ...] = (
    # (type, percent of active lines that run it, trains per day range)
    ("local", 100, (40, 120)),
    ("rapid", 50, (15, 50)),
    ("express", 30, (8, 30)),
    ("limited_express", 15, (4, 16)),
)
DIRECTIONS = ("上り", "下り")
DAY_TYPES = ("weekday", "holiday")

# (cause, weight, delay minutes range)
DELAY_CAUSES: tuple[tuple[str, int, tuple[int, int]], ...] = (
    ("人身事故", 9, (30, 180)),
    ("信号故障", 14, (10, 90)),
    ("車両点検", 22, (5, 40)),
    ("強風", 10, (10, 120)),
    ("大雨", 8, (15, 240)),
    ("急病人対応", 18, (5, 25)),
    ("踏切安全確認", 13, (5, 30)),
    ("線路内立ち入り", 6, (10, 60)),
)

BOARDING_TIERS = (300, 1500, 6000, 20000, 60000, 150000)
BOARDING_TIER_WEIGHTS = (30, 30, 22, 12, 5, 1)
SEASON_PERCENT = (94, 92, 101, 106, 102, 100, 101, 95, 100, 103, 102, 98)
YEAR_PERCENT = {2022: 92, 2023: 100, 2024: 104}

FARE_BAND_EDGES = (
    0, 3000, 6000, 10000, 15000, 20000, 26000, 33000, 41000, 50000, 60000, 75000, 999999,
)  # fmt: skip

_DAY_ZERO = date(1890, 1, 1).toordinal()


def _day(year: int, month: int, day: int) -> int:
    return date(year, month, day).toordinal() - _DAY_ZERO


def _iso(day: int) -> str:
    return date.fromordinal(_DAY_ZERO + day).isoformat()


def _spread(rng: DetRandom, count: int, low: int, high: int, total: int) -> list[int]:
    """``count`` integers in [low, high] that sum to ``total``."""
    values = [rng.bell_int(low, high) for _ in range(count)]
    index = 0
    while sum(values) != total:
        step = 1 if sum(values) < total else -1
        if low <= values[index] + step <= high:
            values[index] += step
        index = (index + 1) % count
    return values


def populate(conn: sqlite3.Connection, rng: DetRandom) -> None:
    conn.executemany("INSERT INTO prefectures VALUES (?, ?)", [row[:2] for row in PREFECTURES])
    conn.executemany(
        "INSERT INTO operators VALUES (?, ?, ?, ?)",
        [(i + 1, ja, en, kind) for i, (ja, en, kind, _) in enumerate(OPERATORS)],
    )

    # --- lines and their home stations ------------------------------------------------
    n_lines = len(OPERATORS) * LINES_PER_OPERATOR
    line_operator = [index // LINES_PER_OPERATOR + 1 for index in range(n_lines)]
    home_counts = _spread(rng, n_lines, 9, 21, N_STATIONS)
    inactive = set(rng.sample(range(n_lines), N_INACTIVE_LINES))
    opened_year = [rng.randint(1895, 2015) for _ in range(n_lines)]

    station_ids = list(range(1, N_STATIONS + 1))
    rng.shuffle(station_ids)
    home_line: dict[int, int] = {}
    station_pref: dict[int, int] = {}
    members: list[list[int]] = []
    cursor = 0
    for line in range(n_lines):
        home_prefs = OPERATORS[line_operator[line] - 1][3]
        main_pref = rng.choice(home_prefs)
        chunk = station_ids[cursor : cursor + home_counts[line]]
        cursor += home_counts[line]
        for station in chunk:
            home_line[station] = line
            station_pref[station] = main_pref if rng.chance(0.8) else rng.choice(home_prefs)
        members.append(list(chunk))

    # --- interchanges: stations that also sit on other lines --------------------------
    by_operator: dict[int, list[int]] = {}
    for station in range(1, N_STATIONS + 1):
        by_operator.setdefault(line_operator[home_line[station]], []).append(station)
    everyone = list(range(1, N_STATIONS + 1))
    for line, extra in enumerate(_spread(rng, n_lines, 3, 10, N_INTERCHANGE_ROWS)):
        added = 0
        while added < extra:
            pool = by_operator[line_operator[line]] if rng.chance(0.6) else everyone
            station = rng.choice(pool)
            if station in members[line]:
                continue
            members[line].insert(rng.randint(0, len(members[line])), station)
            added += 1

    lines_of: dict[int, list[int]] = {station: [] for station in everyone}
    line_stations: list[tuple[int, int, int, int]] = []
    for line, on_line in enumerate(members):
        distance = 0
        for seq, station in enumerate(on_line, start=1):
            if seq > 1:
                distance += rng.randint(800, 6000)
            line_stations.append((line + 1, station, seq, distance))
            lines_of[station].append(line)

    # --- station names: unique for most, repeated across prefectures for a few --------
    combos = [(h, t) for h in range(len(NAME_HEADS)) for t in range(len(NAME_TAILS))]
    unique_names = rng.sample(combos, N_STATIONS - N_DUPLICATE_NAMES)
    naming_order = list(everyone)
    rng.shuffle(naming_order)
    name_of: dict[int, tuple[int, int]] = {}
    originals = naming_order[: len(unique_names)]
    for station, combo in zip(originals, unique_names, strict=True):
        name_of[station] = combo
    for station in naming_order[len(unique_names) :]:
        while True:
            twin = rng.choice(originals)
            if station_pref[twin] != station_pref[station]:
                name_of[station] = name_of[twin]
                break

    def names(station: int) -> tuple[str, str, str]:
        head, tail = NAME_HEADS[name_of[station][0]], NAME_TAILS[name_of[station][1]]
        return head[0] + tail[0], head[1] + tail[1], (head[2] + tail[2]).capitalize()

    # --- stations ---------------------------------------------------------------------
    closed_day: dict[int, int] = {}
    stations: list[tuple[int, str, str, str, int, str, str | None, int]] = []
    for station in everyone:
        line = home_line[station]
        opened = rng.randint(_day(opened_year[line], 1, 1), _day(opened_year[line], 12, 31))
        if rng.chance(0.35):
            opened += rng.randint(365, 365 * 30)
        opened = min(opened, _day(2020, 12, 31))
        all_inactive = all(member in inactive for member in lines_of[station])
        if (all_inactive and rng.chance(0.85)) or rng.chance(0.02):
            closed_day[station] = rng.randint(
                max(opened + 365, _day(1990, 1, 1)), _day(2024, 9, 30)
            )
        unmanned = int(rng.chance(0.12 if len(lines_of[station]) > 1 else 0.34))
        name_ja, name_kana, name_en = names(station)
        closed = closed_day.get(station)
        stations.append(
            (station, name_ja, name_kana, name_en, station_pref[station], _iso(opened),
             None if closed is None else _iso(closed), unmanned)
        )  # fmt: skip
    conn.executemany("INSERT INTO stations VALUES (?, ?, ?, ?, ?, ?, ?, ?)", stations)

    # --- lines (named after a uniquely named home station) ----------------------------
    taken: set[str] = set()
    lines: list[tuple[int, int, str, str, int, int]] = []
    for line in range(n_lines):
        for station in members[line]:
            name_ja, _, name_en = names(station)
            if home_line[station] == line and name_ja not in taken:
                taken.add(name_ja)
                break
        else:
            raise AssertionError("no unique name available for a line")
        suffix_ja, suffix_en = ("本線", "Main Line") if rng.chance(0.2) else ("線", "Line")
        lines.append(
            (line + 1, line_operator[line], f"{name_ja}{suffix_ja}", f"{name_en} {suffix_en}",
             opened_year[line], int(line not in inactive))
        )  # fmt: skip
    conn.executemany("INSERT INTO lines VALUES (?, ?, ?, ?, ?, ?)", lines)
    conn.executemany("INSERT INTO line_stations VALUES (?, ?, ?, ?)", line_stations)

    # --- services (active lines only; one row per day type) ---------------------------
    services: list[tuple[int, int, str, str, str, int]] = []
    line_volume = [0] * n_lines
    for line in range(n_lines):
        if line in inactive:
            continue
        for service_type, percent, (low, high) in SERVICE_TYPES:
            if rng.randint(1, 100) > percent:
                continue
            for direction in DIRECTIONS:
                weekday = rng.randint(low, high)
                for day_type in DAY_TYPES:
                    trains = (
                        weekday if day_type == "weekday" else weekday * rng.randint(60, 90) // 100
                    )
                    services.append(
                        (len(services) + 1, line + 1, service_type, direction, day_type, trains)
                    )
                    line_volume[line] += trains
    conn.executemany("INSERT INTO services VALUES (?, ?, ?, ?, ?, ?)", services)

    # --- monthly boardings, 2022-01 .. 2024-12 ----------------------------------------
    boardings: list[tuple[int, str, int]] = []
    for station in everyone:
        base = rng.weighted_choice(BOARDING_TIERS, BOARDING_TIER_WEIGHTS)
        base = base * rng.randint(60, 140) // 100 * len(lines_of[station])
        closed = closed_day.get(station)
        for year in (2022, 2023, 2024):
            for month in range(1, 13):
                if closed is not None and _day(year, month, 1) >= closed:
                    continue
                factor = SEASON_PERCENT[month - 1] * YEAR_PERCENT[year] * rng.randint(95, 105)
                boardings.append((station, f"{year}-{month:02d}", base * factor // 1_000_000))
    conn.executemany("INSERT INTO station_monthly_boardings VALUES (?, ?, ?)", boardings)

    # --- delays -----------------------------------------------------------------------
    volume_cumulative = list(accumulate(line_volume))
    cause_names = [cause for cause, _, _ in DELAY_CAUSES]
    cause_weights = [weight for _, weight, _ in DELAY_CAUSES]
    cause_range = {cause: span for cause, _, span in DELAY_CAUSES}
    drafts: list[tuple[int, int, int | None, str, int]] = []
    for _ in range(N_DELAYS):
        line = bisect_left(volume_cumulative, rng.randint(1, volume_cumulative[-1]))
        where = None if rng.chance(0.25) else rng.choice(members[line])
        cause = rng.weighted_choice(cause_names, cause_weights)
        low, high = cause_range[cause]
        day = rng.randint(_day(2022, 1, 1), _day(2024, 12, 31))
        drafts.append((day, line + 1, where, cause, rng.bell_int(low, high)))
    drafts.sort(key=lambda d: (d[0], d[1], d[3], d[4], -1 if d[2] is None else d[2]))
    conn.executemany(
        "INSERT INTO delays VALUES (?, ?, ?, ?, ?, ?)",
        [
            (index + 1, line_id, where, _iso(day), cause, minutes)
            for index, (day, line_id, where, cause, minutes) in enumerate(drafts)
        ],
    )

    # --- fares (distance bands per operator) ------------------------------------------
    fares: list[tuple[int, int, int, int]] = []
    for operator in range(1, len(OPERATORS) + 1):
        base = rng.randint(13, 20) * 10
        step = rng.randint(3, 6) * 10
        for band in range(len(FARE_BAND_EDGES) - 1):
            low_m = FARE_BAND_EDGES[band] + (1 if band else 0)
            fares.append((operator, low_m, FARE_BAND_EDGES[band + 1], base + band * step))
    conn.executemany("INSERT INTO fares VALUES (?, ?, ?, ?)", fares)


SPEC = SchemaSpec(
    schema_id="transit",
    ddl=DDL,
    populate=populate,
    seed=20261004,
    digest="2174caf9f340345962fe3f36048980688e2c435afed3e36cc2213909299cd5c4",
)
