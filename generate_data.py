"""
Generate the sample dataset for the demand forecasting project.

All data is made up. It imitates daily quick-commerce sales (Blinkit, Zepto,
Swiggy Instamart combined) for a snack and beverage brand with 10 products,
from 1 Dec 2024 to 30 Nov 2026.

What is built into the demand on purpose, so the analysis has something to find:
- growth over time (quick commerce is growing fast)
- a weekly pattern (weekends sell more)
- yearly seasonality (cold drinks peak in summer, oats and honey in winter)
- festivals (Holi, Raksha Bandhan, Diwali, New Year)
- salary days (first 5 days of the month)
- promotions with a price cut
- random day-to-day noise

Run:  python generate_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START, END = "2024-12-01", "2026-11-30"   # history
FC_START, FC_END = "2026-12-01", "2026-12-28"  # forecast window (promo plan only)

OUT = Path(__file__).parent / "data"

# sku, product, category, MRP (Rs), base units/day, yearly growth, season type, noise
PRODUCTS = [
    ("SKU01", "Protein bar (pack of 6)", "Snacks",     349, 210, 0.45, "flat",   0.16),
    ("SKU02", "Peanut butter 500 g",     "Spreads",    299, 120, 0.35, "winter", 0.18),
    ("SKU03", "Trail mix 200 g",         "Snacks",     249, 140, 0.40, "festive",0.20),
    ("SKU04", "Rolled oats 1 kg",        "Breakfast",  199, 160, 0.25, "winter", 0.15),
    ("SKU05", "Organic honey 500 g",     "Spreads",    329,  70, 0.30, "winter", 0.24),
    ("SKU06", "Cold coffee can 4-pack",  "Beverages",  240, 150, 0.55, "summer", 0.20),
    ("SKU07", "Coconut water 1 L",       "Beverages",  120, 190, 0.40, "summer", 0.17),
    ("SKU08", "Roasted makhana 100 g",   "Snacks",     149, 110, 0.60, "festive",0.22),
    ("SKU09", "Dark chocolate 100 g",    "Snacks",     175,  95, 0.35, "festive",0.25),
    ("SKU10", "Granola 450 g",           "Breakfast",  379,  55, 0.30, "winter", 0.28),
]

# festival date: (days before it starts to rise, peak uplift)
FESTIVALS = {
    "2024-12-31": ("New Year", 3, 0.35),
    "2025-03-14": ("Holi", 4, 0.30),
    "2025-08-09": ("Raksha Bandhan", 5, 0.40),
    "2025-10-20": ("Diwali", 10, 0.90),
    "2025-12-31": ("New Year", 3, 0.35),
    "2026-03-04": ("Holi", 4, 0.30),
    "2026-08-28": ("Raksha Bandhan", 5, 0.40),
    "2026-11-08": ("Diwali", 10, 0.90),
    "2026-12-31": ("New Year", 3, 0.35),
}
# how strongly each season type reacts to festivals
FESTIVE_SENSITIVITY = {"festive": 1.0, "flat": 0.5, "winter": 0.4, "summer": 0.3}

WEEKDAY = np.array([0.92, 0.90, 0.93, 0.97, 1.05, 1.15, 1.18])  # Mon..Sun


def festival_effect(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Uplift (0 = none) for every date, plus the name of the nearest festival."""
    uplift = np.zeros(len(dates))
    name = np.array([""] * len(dates), dtype=object)
    for day, (fest, lead, peak) in FESTIVALS.items():
        d = pd.Timestamp(day)
        delta = (dates - d).days.values
        # rises linearly over `lead` days, peaks on the day, drops after 1 day
        ramp = np.where((delta >= -lead) & (delta <= 0), (lead + delta + 1) / (lead + 1), 0.0)
        ramp = np.where(delta == 1, 0.3, ramp)
        better = ramp * peak > uplift
        uplift = np.where(better, ramp * peak, uplift)
        name = np.where(better & (ramp > 0), fest, name)
    return pd.DataFrame({"date": dates, "festival_uplift": uplift, "festival": name})


def season_curve(kind: str, doy: np.ndarray) -> np.ndarray:
    angle = 2 * np.pi * doy / 365.25
    if kind == "summer":   # peak around mid May
        return 1 + 0.38 * np.cos(angle - 2 * np.pi * 135 / 365.25)
    if kind == "winter":   # peak around mid January
        return 1 + 0.20 * np.cos(angle - 2 * np.pi * 15 / 365.25)
    if kind == "festive":  # mild autumn lift
        return 1 + 0.08 * np.cos(angle - 2 * np.pi * 290 / 365.25)
    return np.ones_like(doy, dtype=float)


def promo_calendar(rng, dates, skus) -> pd.DataFrame:
    """Each SKU gets 3-6 day promotions roughly every 5-7 weeks, discount 10-25%."""
    rows = []
    for sku in skus:
        i = int(rng.integers(5, 30))
        while i < len(dates):
            length = int(rng.integers(3, 7))
            disc = float(rng.choice([0.10, 0.15, 0.20, 0.25]))
            for j in range(i, min(i + length, len(dates))):
                rows.append((dates[j], sku, disc))
            i += length + int(rng.integers(35, 50))
    return pd.DataFrame(rows, columns=["date", "sku", "discount"])


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT.mkdir(exist_ok=True)

    hist = pd.date_range(START, END, freq="D")
    allday = pd.date_range(START, FC_END, freq="D")
    fest = festival_effect(allday)
    promos = promo_calendar(rng, allday, [p[0] for p in PRODUCTS])

    frames = []
    for sku, product, cat, mrp, base, growth, season, noise in PRODUCTS:
        df = fest.copy()
        df["sku"] = sku
        t = (df["date"] - df["date"].iloc[0]).dt.days.values / 365.25
        doy = df["date"].dt.dayofyear.values
        dow = df["date"].dt.dayofweek.values
        dom = df["date"].dt.day.values

        df = df.merge(promos[promos.sku == sku][["date", "discount"]], on="date", how="left")
        df["discount"] = df["discount"].fillna(0.0)
        df["promo"] = (df["discount"] > 0).astype(int)

        # price elasticity: roughly 2.5% more units per 1% discount
        promo_lift = 1 + 2.5 * df["discount"].values
        level = base * (1 + growth) ** t
        mean = (
            level
            * WEEKDAY[dow]
            * season_curve(season, doy)
            * (1 + FESTIVE_SENSITIVITY[season] * df["festival_uplift"].values)
            * np.where(dom <= 5, 1.08, 1.0)
            * promo_lift
        )
        # gamma noise around the mean, rounded to whole units
        shape = 1 / noise**2
        units = rng.gamma(shape, mean / shape)
        df["units"] = np.round(units).astype(int)
        df["price"] = np.round(mrp * (1 - df["discount"]), 0).astype(int)
        df["product"], df["category"], df["mrp"] = product, cat, mrp
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)

    sales = full[full.date <= END][
        ["date", "sku", "units", "price", "promo"]
    ].sort_values(["date", "sku"])
    sales.to_csv(OUT / "daily_sales.csv", index=False)

    pd.DataFrame(
        [(p[0], p[1], p[2], p[3]) for p in PRODUCTS],
        columns=["sku", "product", "category", "mrp"],
    ).to_csv(OUT / "products.csv", index=False)

    cal = full[full.sku == "SKU01"][["date", "festival"]].copy()
    cal = cal[cal.festival != ""]
    cal.to_csv(OUT / "festival_calendar.csv", index=False)

    plan = full[(full.date >= FC_START) & (full.promo == 1)][["date", "sku", "price"]]
    plan.to_csv(OUT / "promo_plan_dec2026.csv", index=False)

    # stock position on 30 Nov 2026: a few SKUs are deliberately running low
    last28 = sales[sales.date > pd.Timestamp(END) - pd.Timedelta(days=28)]
    avg = last28.groupby("sku")["units"].mean()
    cover_days = {"SKU01": 6, "SKU02": 21, "SKU03": 5, "SKU04": 18, "SKU05": 9,
                  "SKU06": 25, "SKU07": 14, "SKU08": 4, "SKU09": 16, "SKU10": 30}
    lead = {"SKU01": 7, "SKU02": 10, "SKU03": 7, "SKU04": 7, "SKU05": 14,
            "SKU06": 5, "SKU07": 4, "SKU08": 7, "SKU09": 10, "SKU10": 14}
    inv = pd.DataFrame({
        "sku": avg.index,
        "stock_on_hand": [int(avg[s] * cover_days[s]) for s in avg.index],
        "lead_time_days": [lead[s] for s in avg.index],
        "case_size": [24, 12, 24, 12, 12, 24, 12, 30, 24, 12],
    })
    inv.to_csv(OUT / "inventory_30nov2026.csv", index=False)

    print(f"daily_sales.csv: {len(sales):,} rows, {sales.units.sum():,} units")


if __name__ == "__main__":
    main()
