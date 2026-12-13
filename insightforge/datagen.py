"""Deterministic synthetic e-commerce dataset ("ShopLens") with planted insights.

The dataset is generated from a fixed seed, so every run produces the same
database. Several business stories are deliberately planted so that the agents
have something real to discover, and so the eval can check whether they find it:

  P1  Seasonality: November/December volume is ~1.6x baseline, small July bump.
  P2  North region decline: a carrier change in March 2025 raised North shipping
      times to 5-10 days -> more "Delivery Delay" tickets -> North order volume
      falls ~35% by December 2025 while the other regions keep growing.
  P3  Product defect: "AeroBuds Pro" returns jump from ~5% to ~30% from June 2025.
  P4  Marketplace channel: deeper discounts (~15% vs ~5%) -> thinner margins.
  P5  Mobile App share of orders grows from ~25% to ~45% over two years.

Run:  python -m insightforge data   (writes data/shop.db and data/shop.docs.json)
"""

from __future__ import annotations

import bisect
import json
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

SEED = 42
START = date(2024, 1, 1)
END = date(2025, 12, 31)

REGIONS = {
    "North": (0.22, ["Leeds", "Newcastle", "York", "Sheffield"]),
    "South": (0.20, ["Brighton", "Southampton", "Portsmouth", "Exeter"]),
    "East": (0.22, ["Norwich", "Cambridge", "Ipswich", "Colchester"]),
    "West": (0.24, ["Bristol", "Bath", "Plymouth", "Gloucester"]),
    "Central": (0.12, ["Birmingham", "Coventry", "Leicester", "Nottingham"]),
}

FIRST = ["Aarav", "Maya", "Liam", "Olivia", "Noah", "Ava", "Ethan", "Zara", "Leo", "Isla",
         "Arjun", "Mia", "Oscar", "Priya", "Lucas", "Sofia", "Kabir", "Grace", "Ivy", "Rohan"]
LAST = ["Shah", "Smith", "Patel", "Jones", "Khan", "Brown", "Singh", "Taylor", "Wilson",
        "Evans", "Walker", "Mehta", "Clarke", "Hughes", "Wood", "Rao", "Hall", "Green"]

# (name, category, unit_price, unit_cost, popularity weight)
PRODUCTS = [
    ("AeroBuds Pro", "Electronics", 129.0, 70.0, 9),
    ("AeroBuds Lite", "Electronics", 59.0, 30.0, 7),
    ("VoltCharge 65W", "Electronics", 39.0, 15.0, 8),
    ("PixelView 27in Monitor", "Electronics", 249.0, 170.0, 3),
    ("StreamCam HD", "Electronics", 79.0, 41.0, 4),
    ("SoundBar Mini", "Electronics", 149.0, 92.0, 3),
    ("SmartPlug Duo", "Electronics", 29.0, 11.0, 6),
    ("TrailFit Watch", "Electronics", 199.0, 120.0, 4),
    ("BrewMaster Kettle", "Home & Kitchen", 45.0, 19.0, 6),
    ("ChefLine Knife Set", "Home & Kitchen", 89.0, 38.0, 4),
    ("AirCrisp Fryer", "Home & Kitchen", 119.0, 64.0, 5),
    ("Nordic Throw Blanket", "Home & Kitchen", 39.0, 14.0, 5),
    ("PureMist Diffuser", "Home & Kitchen", 32.0, 12.0, 5),
    ("CastIron Skillet", "Home & Kitchen", 49.0, 21.0, 4),
    ("StackSmart Containers", "Home & Kitchen", 24.0, 8.0, 6),
    ("Everyday Tee", "Apparel", 18.0, 6.0, 9),
    ("Urban Hoodie", "Apparel", 45.0, 17.0, 6),
    ("Stride Runner Shoes", "Apparel", 95.0, 44.0, 5),
    ("Merino Socks 3-Pack", "Apparel", 22.0, 8.0, 7),
    ("StormShell Jacket", "Apparel", 139.0, 66.0, 3),
    ("Flex Chinos", "Apparel", 55.0, 22.0, 4),
    ("GlowSerum", "Beauty", 34.0, 9.0, 7),
    ("HydraCream", "Beauty", 28.0, 7.0, 7),
    ("SilkTouch Hair Dryer", "Beauty", 79.0, 38.0, 3),
    ("SunGuard SPF50", "Beauty", 19.0, 5.0, 6),
    ("Botanica Shampoo", "Beauty", 14.0, 4.0, 8),
    ("CoreGrip Yoga Mat", "Sports", 35.0, 13.0, 5),
    ("PowerBand Set", "Sports", 25.0, 8.0, 5),
    ("HydroFlask 1L", "Sports", 32.0, 12.0, 6),
    ("TrailLite Backpack", "Sports", 69.0, 31.0, 4),
    ("Adjustable Dumbbells", "Sports", 179.0, 105.0, 2),
    ("The Data Detective", "Books", 22.0, 9.0, 4),
    ("Midnight Orchard", "Books", 15.0, 6.0, 5),
    ("Cooking with Spice", "Books", 27.0, 11.0, 3),
    ("Mindful Minutes", "Books", 13.0, 5.0, 4),
]

CHANNELS = ["Web", "Mobile App", "Marketplace"]
ACQ_CHANNELS = [("Organic", 0.35), ("Paid Search", 0.30), ("Social", 0.20), ("Referral", 0.15)]
TICKET_CATEGORIES = ["Delivery Delay", "Damaged Item", "Wrong Item", "Refund Request", "Other"]

DOCS = {
    "description": "ShopLens: a UK online retailer. Two years of orders (2024-01-01 to 2025-12-31).",
    "tables": {
        "customers": {
            "_": "One row per customer.",
            "customer_id": "Primary key.",
            "region": "Sales region: North, South, East, West, Central.",
            "segment": "Consumer or Business.",
            "signup_date": "ISO date (YYYY-MM-DD) the account was created.",
            "acquisition_channel": "How the customer was acquired: Organic, Paid Search, Social, Referral.",
        },
        "products": {
            "_": "Product catalogue. unit_price is the current list price; historical prices live on order_items.",
            "unit_cost": "Cost of goods per unit (GBP). Use for margin calculations.",
        },
        "orders": {
            "_": "One row per order. Join customers for region.",
            "order_date": "ISO date (YYYY-MM-DD). Use strftime('%Y', order_date) / strftime('%Y-%m', order_date) for grouping.",
            "channel": "Sales channel: Web, Mobile App, Marketplace.",
            "status": "Delivered, Returned, or Cancelled.",
            "shipping_days": "Days from order to delivery. NULL for cancelled orders.",
        },
        "order_items": {
            "_": "Line items. unit_price is the price actually charged before discount (GBP).",
            "discount_rate": "Fraction between 0 and 1 (0.15 = 15% off).",
        },
        "support_tickets": {
            "_": "Customer support tickets, linked to an order.",
            "opened_date": "ISO date the ticket was opened.",
            "category": "Delivery Delay, Damaged Item, Wrong Item, Refund Request, Other.",
            "resolution_hours": "Hours until the ticket was resolved.",
            "csat_score": "Customer satisfaction, 1 (worst) to 5 (best).",
        },
        "marketing_spend": {
            "_": "Monthly marketing spend by paid channel.",
            "month": "YYYY-MM.",
            "spend_gbp": "Spend in GBP.",
        },
    },
    "metrics": {
        "net_revenue": "SUM(oi.quantity * oi.unit_price * (1 - oi.discount_rate)) over orders with status = 'Delivered'. Returned and cancelled orders are excluded.",
        "gross_margin": "net_revenue - SUM(oi.quantity * p.unit_cost) over Delivered orders (join products p).",
        "gross_margin_pct": "gross_margin / net_revenue * 100.",
        "return_rate": "Returned orders / (Delivered + Returned orders). Cancelled orders are excluded from the denominator.",
        "aov": "Average order value = net_revenue / number of Delivered orders.",
        "units_sold": "SUM(oi.quantity) over Delivered orders.",
    },
}


def _season(d: date) -> float:
    return {11: 1.55, 12: 1.7, 7: 1.2, 1: 0.85, 2: 0.85}.get(d.month, 1.0)


def _months_since(d: date, y: int, m: int) -> int:
    return (d.year - y) * 12 + (d.month - m)


def _region_weight(region: str, base: float, d: date) -> float:
    if region == "North" and d >= date(2025, 4, 1):
        decline = 0.35 * min(1.0, (_months_since(d, 2025, 4) + 1) / 9)
        return base * (1 - decline)
    return base


def _choose(rng: random.Random, pairs):
    names, weights = zip(*pairs)
    return rng.choices(names, weights=weights, k=1)[0]


def generate(db_path: str | Path = "data/shop.db", seed: int = SEED) -> Path:
    rng = random.Random(seed)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY, full_name TEXT, city TEXT, region TEXT,
            segment TEXT, signup_date TEXT, acquisition_channel TEXT);
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY, product_name TEXT, category TEXT,
            unit_price REAL, unit_cost REAL);
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(customer_id),
            order_date TEXT, channel TEXT, status TEXT, shipping_days INTEGER);
        CREATE TABLE order_items (
            order_item_id INTEGER PRIMARY KEY, order_id INTEGER REFERENCES orders(order_id),
            product_id INTEGER REFERENCES products(product_id), quantity INTEGER,
            unit_price REAL, discount_rate REAL);
        CREATE TABLE support_tickets (
            ticket_id INTEGER PRIMARY KEY, order_id INTEGER REFERENCES orders(order_id),
            opened_date TEXT, category TEXT, resolution_hours REAL, csat_score INTEGER);
        CREATE TABLE marketing_spend (
            month TEXT, channel TEXT, spend_gbp REAL, PRIMARY KEY (month, channel));
        CREATE INDEX idx_orders_date ON orders(order_date);
        CREATE INDEX idx_orders_customer ON orders(customer_id);
        CREATE INDEX idx_items_order ON order_items(order_id);
        """
    )

    # --- products -------------------------------------------------------
    products = []
    for pid, (name, cat, price, cost, pop) in enumerate(PRODUCTS, start=1):
        products.append((pid, name, cat, price, cost, pop))
        # list price reflects the 2025 electronics price rise
        list_price = round(price * 1.08, 2) if cat == "Electronics" else price
        cur.execute("INSERT INTO products VALUES (?,?,?,?,?)", (pid, name, cat, list_price, cost))
    aerobuds_id = next(p[0] for p in products if p[1] == "AeroBuds Pro")
    prod_weights = [p[5] for p in products]

    # --- customers ------------------------------------------------------
    n_customers = 6000
    signup_start, signup_end = date(2023, 6, 1), date(2025, 12, 15)
    span = (signup_end - signup_start).days
    by_region: dict[str, list[tuple[date, int]]] = {r: [] for r in REGIONS}
    region_pairs = [(r, w) for r, (w, _) in REGIONS.items()]
    for cid in range(1, n_customers + 1):
        region = _choose(rng, region_pairs)
        city = rng.choice(REGIONS[region][1])
        # more signups later in the period (growing business)
        signup = signup_start + timedelta(days=int(span * (rng.random() ** 0.8)))
        segment = "Business" if rng.random() < 0.2 else "Consumer"
        acq = _choose(rng, ACQ_CHANNELS)
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        cur.execute(
            "INSERT INTO customers VALUES (?,?,?,?,?,?,?)",
            (cid, name, city, region, segment, signup.isoformat(), acq),
        )
        by_region[region].append((signup, cid))
    for r in by_region:
        by_region[r].sort()
    signup_index = {r: [s for s, _ in v] for r, v in by_region.items()}

    # --- orders, items, tickets ------------------------------------------
    order_id = item_id = ticket_id = 0
    d = START
    total_days = (END - START).days
    while d <= END:
        t = (d - START).days / total_days
        growth = 1.0 + 0.30 * t
        n_orders = max(0, int(rng.gauss(34 * growth * _season(d), 4)))
        weights = [(r, _region_weight(r, w, d)) for r, (w, _) in REGIONS.items()]
        mobile_share = 0.25 + 0.20 * t
        chan_pairs = [("Web", 1 - mobile_share - 0.15), ("Mobile App", mobile_share), ("Marketplace", 0.15)]
        for _ in range(n_orders):
            region = _choose(rng, weights)
            k = bisect.bisect_right(signup_index[region], d)
            if k == 0:
                continue
            # bias towards long-standing customers -> realistic repeat purchasing
            idx = int(k * (rng.random() ** 0.6))
            cid = by_region[region][min(idx, k - 1)][1]
            channel = _choose(rng, chan_pairs)
            order_id += 1

            n_items = _choose(rng, [(1, 0.55), (2, 0.28), (3, 0.12), (4, 0.05)])
            picked = rng.choices(products, weights=prod_weights, k=n_items)
            has_aerobuds = any(p[0] == aerobuds_id for p in picked)

            if rng.random() < 0.03:
                status, ship = "Cancelled", None
            else:
                if region == "North" and d >= date(2025, 3, 1):
                    ship = rng.randint(5, 10)
                else:
                    ship = rng.randint(2, 5)
                p_return = 0.05
                if has_aerobuds and d >= date(2025, 6, 1):
                    p_return = 0.30
                status = "Returned" if rng.random() < p_return else "Delivered"

            cur.execute(
                "INSERT INTO orders VALUES (?,?,?,?,?,?)",
                (order_id, cid, d.isoformat(), channel, status, ship),
            )

            for p in picked:
                item_id += 1
                base_price = p[3] * (1.08 if p[2] == "Electronics" and d.year >= 2025 else 1.0)
                if channel == "Marketplace":
                    disc = rng.uniform(0.10, 0.20)
                else:
                    disc = rng.choice([0, 0, 0, 0.05, 0.10, 0.15])
                if d.month in (11, 12):
                    disc = min(0.35, disc + 0.05)
                qty = 1 if rng.random() < 0.8 else rng.randint(2, 3)
                cur.execute(
                    "INSERT INTO order_items VALUES (?,?,?,?,?,?)",
                    (item_id, order_id, p[0], qty, round(base_price, 2), round(disc, 4)),
                )

            # support tickets
            if status == "Cancelled":
                continue
            category = None
            if ship is not None and ship >= 6 and rng.random() < 0.30:
                category = "Delivery Delay"
            elif status == "Returned" and rng.random() < 0.5:
                category = rng.choice(["Damaged Item", "Refund Request", "Wrong Item"])
            elif rng.random() < 0.04:
                category = _choose(rng, [("Other", 0.4), ("Wrong Item", 0.2), ("Refund Request", 0.2),
                                         ("Damaged Item", 0.1), ("Delivery Delay", 0.1)])
            if category:
                ticket_id += 1
                opened = d + timedelta(days=(ship or 3) + rng.randint(0, 3))
                hours = round(rng.lognormvariate(3.0, 0.6) * (1.5 if category == "Delivery Delay" else 1.0), 1)
                base_csat = {"Delivery Delay": 2.4, "Damaged Item": 2.9, "Refund Request": 3.2}.get(category, 3.6)
                csat = max(1, min(5, round(rng.gauss(base_csat, 0.9))))
                cur.execute(
                    "INSERT INTO support_tickets VALUES (?,?,?,?,?,?)",
                    (ticket_id, order_id, opened.isoformat(), category, hours, csat),
                )
        d += timedelta(days=1)

    # --- marketing spend --------------------------------------------------
    for year in (2024, 2025):
        for month in range(1, 13):
            m = f"{year}-{month:02d}"
            for chan, base in (("Paid Search", 18000), ("Social", 9000), ("Affiliates", 5000), ("Email", 1500)):
                mult = 2.0 if (chan == "Social" and year == 2025) else 1.0
                seasonal = 1.4 if month in (11, 12) else 1.0
                spend = round(base * mult * seasonal * rng.uniform(0.9, 1.1), 2)
                cur.execute("INSERT INTO marketing_spend VALUES (?,?,?)", (m, chan, spend))

    conn.commit()
    conn.close()

    docs_path = db_path.with_suffix(".docs.json")
    docs_path.write_text(json.dumps(DOCS, indent=2))
    return db_path


if __name__ == "__main__":
    print(generate())
