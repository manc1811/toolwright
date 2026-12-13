"""``shop``: a fictional Japanese online retailer. All money is integer yen.

The schema is deliberately familiar (customers, orders, products) but carries traps
that punish a model which guesses instead of looking:

* two prices: ``products.list_price`` vs ``order_items.unit_price`` (they differ on
  roughly 30% of order lines);
* order statuses ``cancelled`` / ``returned`` that only the data reveals;
* soft delete: ``customers.withdrawn_at IS NOT NULL`` means the customer has left;
* two prefecture links: ``customers.pref_code`` (residence) vs
  ``orders.ship_pref_code`` (destination, an undeclared foreign key);
* prefectures stored as codes, names only in ``prefectures``;
* dates stored as text, ``ordered_at`` with a time part;
* names that are not keys: customers share full names, product names repeat across
  categories;
* a two-level category tree (``categories.parent_id``).

The generator also guarantees a few facts tasks rely on: the most expensive product
is discontinued, and some products that are still on sale have never been ordered.
"""

from __future__ import annotations

import sqlite3
from bisect import bisect_left
from datetime import date
from itertools import accumulate

from toolwright_rl.envs.sql.datagen import DetRandom
from toolwright_rl.envs.sql.schemas._japan import (
    GIVEN_NAMES,
    PREF_CODES,
    PREF_WEIGHTS,
    PREFECTURES,
    SURNAMES,
)
from toolwright_rl.envs.sql.schemas._spec import SchemaSpec

DDL = """
CREATE TABLE prefectures (
    pref_code INTEGER PRIMARY KEY,
    name_ja TEXT NOT NULL,
    name_en TEXT NOT NULL,
    region_ja TEXT NOT NULL,
    region_en TEXT NOT NULL
);
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    name_kana TEXT NOT NULL,
    email TEXT,
    pref_code INTEGER NOT NULL REFERENCES prefectures(pref_code),
    registered_on TEXT NOT NULL,
    member_rank TEXT NOT NULL,
    withdrawn_at TEXT
);
CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    name_ja TEXT NOT NULL,
    name_en TEXT NOT NULL,
    parent_id INTEGER REFERENCES categories(category_id)
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category_id INTEGER NOT NULL REFERENCES categories(category_id),
    list_price INTEGER NOT NULL,
    is_discontinued INTEGER NOT NULL,
    released_on TEXT NOT NULL
);
CREATE TABLE coupons (
    coupon_id INTEGER PRIMARY KEY,
    code TEXT NOT NULL,
    discount_yen INTEGER NOT NULL,
    valid_from TEXT NOT NULL,
    valid_to TEXT NOT NULL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    ordered_at TEXT NOT NULL,
    status TEXT NOT NULL,
    ship_pref_code INTEGER NOT NULL,
    shipped_at TEXT,
    coupon_id INTEGER REFERENCES coupons(coupon_id)
);
CREATE TABLE order_items (
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    line_no INTEGER NOT NULL,
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL,
    unit_price INTEGER NOT NULL,
    PRIMARY KEY (order_id, line_no)
);
CREATE TABLE reviews (
    review_id INTEGER PRIMARY KEY,
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    rating INTEGER NOT NULL,
    posted_on TEXT NOT NULL,
    body TEXT
);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_order_items_product ON order_items(product_id);
CREATE INDEX idx_reviews_product ON reviews(product_id);
"""

N_CUSTOMERS = 5000
N_DUPLICATE_NAMES = 150
N_ORDERS = 20000
N_REVIEWS = 9000
N_COUPONS = 60
PRODUCTS_PER_CATEGORY = 25
N_NEVER_ORDERED = 36

# (name_ja, name_en, price range in yen, children)
# child = (name_ja, name_en, item nouns)
CATEGORY_TREE: tuple[
    tuple[str, str, tuple[int, int], tuple[tuple[str, str, tuple[str, ...]], ...]], ...
] = (
    ("キッチン用品", "Kitchenware", (600, 9000), (
        ("食器", "Tableware", ("マグカップ", "茶碗", "平皿", "小鉢", "グラス")),
        ("調理器具", "Cookware", ("フライパン", "片手鍋", "包丁", "まな板", "おたま")),
        ("保存容器", "Food Storage", ("保存瓶", "弁当箱", "密閉容器", "水筒", "ランチバッグ")),
        ("カトラリー", "Cutlery", ("箸", "スプーン", "フォーク", "ナイフ", "箸置き")),
    )),
    ("文房具", "Stationery", (200, 6000), (
        ("ノート", "Notebooks", ("A5ノート", "B5ノート", "方眼ノート", "メモ帳", "付箋")),
        ("筆記具", "Writing Instruments", ("ボールペン", "万年筆", "シャープペン", "蛍光ペン", "筆ペン")),
        ("ファイル", "Files and Binders", ("クリアファイル", "バインダー", "書類ケース", "名刺ホルダー", "ケース")),
        ("手帳", "Planners", ("週間手帳", "月間手帳", "日記帳", "手帳カバー", "ケース")),
    )),
    ("家電", "Home Appliances", (3000, 60000), (
        ("照明", "Lighting", ("デスクライト", "フロアライト", "間接照明", "常夜灯", "LEDランタン")),
        ("調理家電", "Kitchen Appliances", ("電気ケトル", "トースター", "炊飯器", "ミキサー", "ホットプレート")),
        ("空調", "Air Care", ("加湿器", "空気清浄機", "扇風機", "サーキュレーター", "除湿機")),
        ("美容家電", "Beauty Appliances", ("ドライヤー", "ヘアアイロン", "電動歯ブラシ", "美顔器", "シェーバー")),
    )),
    ("インテリア", "Interior", (1500, 30000), (
        ("収納", "Storage", ("収納ボックス", "本棚", "ハンガーラック", "バスケット", "ケース")),
        ("寝具", "Bedding", ("枕", "掛け布団", "敷きパッド", "毛布", "枕カバー")),
        ("カーテン", "Curtains", ("遮光カーテン", "レースカーテン", "ロールスクリーン", "のれん", "タッセル")),
        ("ラグ", "Rugs", ("玄関マット", "キッチンマット", "ラグマット", "い草ラグ", "バスマット")),
    )),
    ("食品", "Food", (400, 5000), (
        ("お茶", "Tea", ("煎茶", "ほうじ茶", "玄米茶", "抹茶", "ギフトセット")),
        ("コーヒー", "Coffee", ("ドリップバッグ", "コーヒー豆", "カフェオレベース", "水出しコーヒー", "ギフトセット")),
        ("菓子", "Sweets", ("どら焼き", "羊羹", "せんべい", "クッキー", "ギフトセット")),
        ("調味料", "Seasonings", ("醤油", "味噌", "だしパック", "ぽん酢", "七味唐辛子")),
    )),
    ("ファッション雑貨", "Fashion Accessories", (1500, 25000), (
        ("バッグ", "Bags", ("トートバッグ", "リュック", "ショルダーバッグ", "エコバッグ", "ポーチ")),
        ("財布", "Wallets", ("長財布", "二つ折り財布", "小銭入れ", "カードケース", "キーケース")),
        ("帽子", "Hats", ("キャップ", "ニット帽", "バケットハット", "麦わら帽子", "ベレー帽")),
        ("傘", "Umbrellas", ("長傘", "折りたたみ傘", "日傘", "傘カバー", "レインコート")),
    )),
    ("スポーツ・アウトドア", "Sports and Outdoors", (1200, 40000), (
        ("キャンプ用品", "Camping Gear", ("テント", "寝袋", "焚き火台", "チェア", "LEDランタン")),
        ("ランニング", "Running", ("ランニングシューズ", "ウエストポーチ", "アームカバー", "ランニングキャップ", "ボトル")),
        ("ヨガ", "Yoga", ("ヨガマット", "ヨガブロック", "ヨガウェア", "ストラップ", "ボトル")),
        ("登山", "Hiking", ("トレッキングポール", "登山靴", "レインウェア", "ザック", "ヘッドライト")),
    )),
    ("ペット用品", "Pet Supplies", (500, 15000), (
        ("犬用品", "Dog Supplies", ("首輪", "リード", "犬用ベッド", "おやつ", "フードボウル")),
        ("猫用品", "Cat Supplies", ("爪とぎ", "猫じゃらし", "キャットタワー", "猫用ベッド", "フードボウル")),
        ("小動物用品", "Small Pet Supplies", ("ケージ", "回し車", "給水ボトル", "牧草", "巣箱")),
        ("アクアリウム", "Aquarium", ("水槽", "ろ過フィルター", "水草", "底砂", "水槽ライト")),
    )),
)  # fmt: skip

SERIES = ("こはる", "みなも", "あかね", "しずく", "ひなた", "つむぎ", "あおば", "ゆきの")

MEMBER_RANKS = ("regular", "silver", "gold")
MEMBER_RANK_WEIGHTS = (70, 22, 8)
STATUSES = ("delivered", "shipped", "paid", "cancelled", "returned")
STATUS_WEIGHTS = (72, 10, 9, 6, 3)
EMAIL_DOMAINS = ("example.jp", "example.com", "mail.example.net")
ACTIVITY_LEVELS = (0, 1, 3, 8, 20)
ACTIVITY_WEIGHTS = (15, 35, 30, 15, 5)
COUPON_SEASONS = ("SPRING", "SUMMER", "AUTUMN", "WINTER")
COUPON_DISCOUNTS = (300, 500, 800, 1000, 1500, 2000)

REVIEW_BODIES: dict[int, tuple[str, ...]] = {
    5: (
        "とても気に入りました。",
        "期待以上の品質でした。",
        "また購入したいです。",
        "家族にも好評です。",
    ),
    4: ("良い商品だと思います。", "使いやすいです。", "値段のわりに満足です。"),
    3: ("普通です。", "可もなく不可もなく。", "思っていたより小さめでした。"),
    2: ("少し期待はずれでした。", "梱包が雑でした。", "写真と色が違いました。"),
    1: ("すぐに壊れてしまいました。", "二度と買いません。", "届くのが遅すぎます。"),
}

_DAY_ZERO = date(2018, 1, 1).toordinal()


def _day(year: int, month: int, day: int) -> int:
    return date(year, month, day).toordinal() - _DAY_ZERO


def _iso(day: int) -> str:
    return date.fromordinal(_DAY_ZERO + day).isoformat()


def _clock(rng: DetRandom) -> str:
    return f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"


def _pick(rng: DetRandom, cumulative: list[int]) -> int:
    """Index chosen in proportion to the weights behind ``cumulative``."""
    return bisect_left(cumulative, rng.randint(1, cumulative[-1]))


def populate(conn: sqlite3.Connection, rng: DetRandom) -> None:
    conn.executemany(
        "INSERT INTO prefectures VALUES (?, ?, ?, ?, ?)", [row[:5] for row in PREFECTURES]
    )

    # --- customers --------------------------------------------------------------------
    combos = [(s, g) for s in range(len(SURNAMES)) for g in range(len(GIVEN_NAMES))]
    unique = rng.sample(combos, N_CUSTOMERS - N_DUPLICATE_NAMES)
    name_ids = unique + [rng.choice(unique) for _ in range(N_DUPLICATE_NAMES)]
    rng.shuffle(name_ids)

    first_day, last_day = _day(2019, 1, 1), _day(2024, 12, 31)
    customers: list[tuple[int, str, str, str | None, int, str, str, str | None]] = []
    customer_pref: list[int] = []
    customer_span: list[tuple[int, int]] = []
    for index, (s, g) in enumerate(name_ids):
        customer_id = index + 1
        registered = rng.randint(first_day, last_day)
        withdrawn: int | None = None
        if rng.chance(0.06):
            withdrawn = min(registered + rng.randint(30, 900), _day(2025, 3, 31))
        email = None
        if not rng.chance(0.12):
            email = f"user{customer_id:05d}@{rng.choice(EMAIL_DOMAINS)}"
        pref = rng.weighted_choice(PREF_CODES, PREF_WEIGHTS)
        customers.append(
            (
                customer_id,
                f"{SURNAMES[s][0]} {GIVEN_NAMES[g][0]}",
                f"{SURNAMES[s][1]} {GIVEN_NAMES[g][1]}",
                email,
                pref,
                _iso(registered),
                rng.weighted_choice(MEMBER_RANKS, MEMBER_RANK_WEIGHTS),
                None if withdrawn is None else _iso(withdrawn),
            )
        )
        customer_pref.append(pref)
        customer_span.append(
            (registered, last_day if withdrawn is None else min(withdrawn, last_day))
        )
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?)", customers)

    # --- categories and products ------------------------------------------------------
    categories: list[tuple[int, str, str, int | None]] = []
    products: list[list[int | str]] = []
    category_id = 0
    for parent_ja, parent_en, (low, high), children in CATEGORY_TREE:
        category_id += 1
        parent_id = category_id
        categories.append((parent_id, parent_ja, parent_en, None))
        for child_ja, child_en, nouns in children:
            category_id += 1
            categories.append((category_id, child_ja, child_en, parent_id))
            names = [f"{series} {noun}" for series in SERIES for noun in nouns]
            for name in rng.sample(names, PRODUCTS_PER_CATEGORY):
                price = min(rng.randint(low // 10, high // 10), rng.randint(low // 10, high // 10))
                released = rng.randint(_day(2018, 1, 1), _day(2024, 6, 30))
                products.append(
                    [0, name, category_id, price * 10, int(rng.chance(0.12)), _iso(released)]
                )
    rng.shuffle(products)
    for index, product in enumerate(products):
        product[0] = index + 1
    # The single most expensive product is discontinued, so "highest price among products
    # still on sale" differs from "highest price".
    top = max(products, key=lambda p: (int(p[3]), -int(p[0])))
    top[3] = int(top[3]) + 10000
    top[4] = 1
    conn.executemany("INSERT INTO categories VALUES (?, ?, ?, ?)", categories)
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)", products)

    # --- coupons ----------------------------------------------------------------------
    coupons: list[tuple[int, str, int, str, str]] = []
    coupon_windows: list[tuple[int, int]] = []
    for number in range(1, N_COUPONS + 1):
        start = rng.randint(_day(2021, 1, 1), _day(2024, 10, 1))
        end = start + rng.randint(20, 90)
        year = date.fromordinal(_DAY_ZERO + start).year
        code = f"{rng.choice(COUPON_SEASONS)}{year % 100:02d}-{number:02d}"
        coupons.append((number, code, rng.choice(COUPON_DISCOUNTS), _iso(start), _iso(end)))
        coupon_windows.append((start, end))
    conn.executemany("INSERT INTO coupons VALUES (?, ?, ?, ?, ?)", coupons)

    # --- orders -----------------------------------------------------------------------
    activity = [rng.weighted_choice(ACTIVITY_LEVELS, ACTIVITY_WEIGHTS) for _ in customers]
    activity_cumulative = list(accumulate(activity))
    pref_cumulative = list(accumulate(PREF_WEIGHTS))
    orders_open = _day(2021, 1, 1)

    drafts: list[tuple[int, str, int, str, int, int | None]] = []
    while len(drafts) < N_ORDERS:
        index = _pick(rng, activity_cumulative)
        start, end = customer_span[index]
        start = max(start, orders_open)
        if start > end:
            continue
        day = rng.randint(start, end)
        ship_pref = customer_pref[index]
        if rng.chance(0.15):
            ship_pref = PREF_CODES[_pick(rng, pref_cumulative)]
        coupon: int | None = None
        if rng.chance(0.18):
            valid = [i + 1 for i, (lo, hi) in enumerate(coupon_windows) if lo <= day <= hi]
            if valid:
                coupon = rng.choice(valid)
        status = rng.weighted_choice(STATUSES, STATUS_WEIGHTS)
        drafts.append((day, _clock(rng), index + 1, status, ship_pref, coupon))
    drafts.sort(key=lambda d: (d[0], d[1], d[2]))

    orders: list[tuple[int, int, str, str, int, str | None, int | None]] = []
    order_day: list[int] = []
    for index, (day, clock, customer_id, status, ship_pref, coupon_id) in enumerate(drafts):
        shipped_at = None
        if status not in ("paid", "cancelled"):
            shipped_at = f"{_iso(day + rng.randint(1, 5))} {_clock(rng)}"
        ordered_at = f"{_iso(day)} {clock}"
        orders.append(
            (index + 1, customer_id, ordered_at, status, ship_pref, shipped_at, coupon_id)
        )
        order_day.append(day)
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", orders)

    # --- order items ------------------------------------------------------------------
    never_ordered = set(rng.sample(range(1, len(products) + 1), N_NEVER_ORDERED))
    orderable = [int(p[0]) for p in products if int(p[0]) not in never_ordered]
    popularity = [rng.randint(1, 4) * rng.randint(1, 4) * rng.randint(1, 3) for _ in orderable]
    popularity_cumulative = list(accumulate(popularity))
    released_day = {
        int(p[0]): date.fromisoformat(str(p[5])).toordinal() - _DAY_ZERO for p in products
    }
    list_price = {int(p[0]): int(p[3]) for p in products}
    old_products = [pid for pid in orderable if released_day[pid] <= orders_open]

    items: list[tuple[int, int, int, int, int]] = []
    delivered_lines: list[tuple[int, int, int]] = []
    for order_id, customer_id, _, status, _, _, _ in orders:
        day = order_day[order_id - 1]
        chosen: list[int] = []
        for _ in range(rng.weighted_choice((1, 2, 3, 4, 5, 6), (30, 28, 20, 12, 6, 4))):
            product_id = orderable[_pick(rng, popularity_cumulative)]
            if released_day[product_id] > day or product_id in chosen:
                product_id = rng.choice(old_products)
            if product_id in chosen:
                continue
            chosen.append(product_id)
        for line_no, product_id in enumerate(chosen, start=1):
            price = list_price[product_id]
            if rng.chance(0.30):
                price = price * (100 - rng.randint(1, 6) * 5) // 100 // 10 * 10
            quantity = rng.weighted_choice((1, 2, 3, 4, 5), (60, 25, 9, 4, 2))
            items.append((order_id, line_no, product_id, quantity, price))
            if status == "delivered":
                delivered_lines.append((customer_id, product_id, day))
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)

    # --- reviews ----------------------------------------------------------------------
    rng.shuffle(delivered_lines)
    reviewed: set[tuple[int, int]] = set()
    reviews: list[tuple[int, int, str, int, str | None]] = []
    for customer_id, product_id, day in delivered_lines:
        if len(reviews) == N_REVIEWS:
            break
        if (customer_id, product_id) in reviewed:
            continue
        reviewed.add((customer_id, product_id))
        rating = rng.weighted_choice((5, 4, 3, 2, 1), (35, 30, 18, 9, 8))
        body = None if rng.chance(0.40) else rng.choice(REVIEW_BODIES[rating])
        reviews.append((product_id, customer_id, _iso(day + rng.randint(3, 40)), rating, body))
    reviews.sort(key=lambda r: (r[2], r[0], r[1]))
    conn.executemany(
        "INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?)",
        [
            (index + 1, product_id, customer_id, rating, posted_on, body)
            for index, (product_id, customer_id, posted_on, rating, body) in enumerate(reviews)
        ],
    )


SPEC = SchemaSpec(
    schema_id="shop",
    ddl=DDL,
    populate=populate,
    seed=20261003,
    digest="4188be4c268299452de438b4f23c15955f1491a247ffebe0f970c7f129e5624e",
)
