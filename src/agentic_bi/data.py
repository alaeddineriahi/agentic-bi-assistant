"""Synthetic ERP database (a simplified, Sage X3-like sales schema).

Everything here is generated with a fixed seed: no real company data.
Tables: customers, products, sales_orders, order_lines, invoices.
"""
from __future__ import annotations

import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

GOVERNORATES = ["Tunis", "Ariana", "Ben Arous", "Sousse", "Sfax", "Nabeul", "Monastir", "Bizerte", "Gabes", "Kairouan"]
SEGMENTS = ["Enterprise", "SME", "Public sector"]
CATEGORIES = {
    "Networking": (800, 9000),
    "Security": (1200, 15000),
    "Servers": (3000, 25000),
    "Licenses": (200, 4000),
    "Services": (500, 6000),
}
STATUSES = ["delivered", "delivered", "delivered", "invoiced", "pending", "cancelled"]

SCHEMA = """
CREATE TABLE customers (
    customer_id   INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    segment       TEXT NOT NULL,          -- Enterprise | SME | Public sector
    governorate   TEXT NOT NULL,          -- Tunisian region
    created_on    DATE NOT NULL
);
CREATE TABLE products (
    product_id    INTEGER PRIMARY KEY,
    name          TEXT NOT NULL,
    category      TEXT NOT NULL,          -- Networking | Security | Servers | Licenses | Services
    unit_price    REAL NOT NULL,          -- TND, before tax
    unit_cost     REAL NOT NULL           -- TND
);
CREATE TABLE sales_orders (
    order_id      INTEGER PRIMARY KEY,
    customer_id   INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date    DATE NOT NULL,
    status        TEXT NOT NULL,          -- delivered | invoiced | pending | cancelled
    sales_rep     TEXT NOT NULL
);
CREATE TABLE order_lines (
    line_id       INTEGER PRIMARY KEY,
    order_id      INTEGER NOT NULL REFERENCES sales_orders(order_id),
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    quantity      INTEGER NOT NULL,
    unit_price    REAL NOT NULL,          -- price actually charged (TND)
    discount_pct  REAL NOT NULL           -- 0..0.25
);
CREATE TABLE invoices (
    invoice_id    INTEGER PRIMARY KEY,
    order_id      INTEGER NOT NULL REFERENCES sales_orders(order_id),
    invoice_date  DATE NOT NULL,
    due_date      DATE NOT NULL,
    amount        REAL NOT NULL,          -- TND, net of discount
    paid_date     DATE                    -- NULL if unpaid
);
"""

REPS = ["Amira", "Karim", "Sonia", "Youssef", "Ines", "Walid"]


def build_database(path: str | Path, seed: int = 42) -> Path:
    """Create (or overwrite) the SQLite database at `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    rng = random.Random(seed)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)

    customers = []
    for cid in range(1, 301):
        customers.append((
            cid, f"Client {cid:03d}", rng.choices(SEGMENTS, weights=[2, 6, 2])[0],
            rng.choice(GOVERNORATES), (date(2022, 1, 1) + timedelta(days=rng.randint(0, 1200))).isoformat(),
        ))
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)

    products = []
    pid = 1
    for cat, (lo, hi) in CATEGORIES.items():
        for k in range(1, 17):
            price = round(rng.uniform(lo, hi), 2)
            margin = rng.uniform(0.12, 0.45)
            products.append((pid, f"{cat} item {k:02d}", cat, price, round(price * (1 - margin), 2)))
            pid += 1
    con.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)

    orders, lines, invoices = [], [], []
    line_id, inv_id = 1, 1
    start = date(2025, 1, 1)
    for oid in range(1, 4001):
        cust = rng.choice(customers)
        odate = start + timedelta(days=rng.randint(0, 698))   # 2025-01-01 .. 2026-11-30
        status = rng.choice(STATUSES)
        orders.append((oid, cust[0], odate.isoformat(), status, rng.choice(REPS)))
        total = 0.0
        for _ in range(rng.randint(1, 4)):
            prod = rng.choice(products)
            qty = rng.randint(1, 10) if prod[2] in ("Licenses", "Networking") else rng.randint(1, 3)
            disc = rng.choice([0, 0, 0, 0.05, 0.1, 0.15, 0.25]) if cust[2] != "SME" else rng.choice([0, 0, 0.05])
            price = round(prod[3] * rng.uniform(0.95, 1.05), 2)
            lines.append((line_id, oid, prod[0], qty, price, disc))
            total += qty * price * (1 - disc)
            line_id += 1
        if status in ("delivered", "invoiced"):
            idate = odate + timedelta(days=rng.randint(1, 15))
            due = idate + timedelta(days=60)
            paid = None
            if rng.random() < 0.82:
                paid = (idate + timedelta(days=rng.randint(10, 110))).isoformat()
            invoices.append((inv_id, oid, idate.isoformat(), due.isoformat(), round(total, 2), paid))
            inv_id += 1
    con.executemany("INSERT INTO sales_orders VALUES (?,?,?,?,?)", orders)
    con.executemany("INSERT INTO order_lines VALUES (?,?,?,?,?,?)", lines)
    con.executemany("INSERT INTO invoices VALUES (?,?,?,?,?,?)", invoices)
    con.commit()
    con.close()
    return path


if __name__ == "__main__":
    p = build_database(Path(__file__).resolve().parents[2] / "data" / "erp.db")
    print("database written to", p)
