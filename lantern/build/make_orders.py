"""Make files/orders.json: the 60 orders of lantern.shop (LL-48201 to
LL-48260), consistent with the handbook: carriers and tracking formats
(hb-010), rates (hb-007, hb-008), the 13:00 PT rule and business days
(hb-009), fuel only by standard ground to the contiguous US (hb-007).

    python make_orders.py

The orders are fixed relative to TODAY = 2026-12-01 (a Tuesday), the
date lantern.shop.start_return checks the 30-day rule against.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from lantern import data  # noqa: E402

TODAY = dt.date(2026, 12, 1)
HOLIDAYS = {dt.date(2026, 1, 1), dt.date(2026, 5, 25), dt.date(2026, 7, 4),
            dt.date(2026, 9, 7), dt.date(2026, 11, 26),
            dt.date(2026, 12, 25)}
FIRST = """Abby Adrian Aiko Alba Amara Andre Anika Arjun Astrid Beatriz
Bram Callum Camila Celeste Chidi Clara Colm Dalia Dante Delphine Desmond
Elif Emeka Esther Ezra Farah Felix Fiona Greta Hamza Hana Ingrid Isaac
Ivy Jasper Jun Keanu Kirsten Lars Leila Leon Lucia Luka Mabel Malik
Marisol Mateo Mira Nadia Nikhil Nina Odette Omar Paloma Pavel Quinn
Rafael Ravi Ruth Sabine Samir Sanna Selin Silas Soren Tamsin Teodor Thea
Tobias Uma Vera Wren Xavier Yara Yusuf Zane Zofia""".split()
LAST = """Abara Albrecht Alvarez Andersen Arnaud Bakker Barros Bellamy
Bergstrom Calloway Castillo Chandra Corrigan Dahl Delacroix Demir Duarte
Eastman Ebner Falk Ferreira Garnier Gallo Haddad Hartmann Holloway Ibsen
Ishikawa Jansen Kaur Keane Kovac Lambert Larkin Lemaire Lindholm Lucero
Madsen Marchetti Moreau Nakamura Navarro Nieminen Novak Oduya Ostrowski
Pacheco Petrov Quintero Rahman Rasmussen Renner Sabo Salazar Sandoval
Schaefer Silva Sorensen Takeda Tavares Thorne Ueda Valdez Varga Voss
Wakefield Weller Whitlock Yilmaz Zamora Zielinski""".split()
US_CITIES = """Portland, OR|Seattle, WA|Boise, ID|Denver, CO|Salt Lake City, UT
|Bend, OR|Spokane, WA|Sacramento, CA|San Diego, CA|Phoenix, AZ|Austin, TX
|Minneapolis, MN|Madison, WI|Chicago, IL|Asheville, NC|Burlington, VT
|Boston, MA|Ann Arbor, MI|Missoula, MT|Flagstaff, AZ|Boulder, CO
|Eugene, OR|Tacoma, WA|Pittsburgh, PA|Richmond, VA|Duluth, MN|Reno, NV
|Bozeman, MT|Fort Collins, CO|Santa Fe, NM""".replace("\n", "").split("|")
FAR_US = ["Anchorage, AK", "Honolulu, HI"]
ABROAD = [("Vancouver, Canada", 19.95), ("Calgary, Canada", 19.95),
          ("Monterrey, Mexico", 19.95), ("Edinburgh, United Kingdom", 27.95),
          ("Munich, Germany", 27.95), ("Utrecht, Netherlands", 27.95),
          ("Bergen, Norway", 27.95), ("Hobart, Australia", 32.95),
          ("Sapporo, Japan", 32.95), ("Wellington, New Zealand", 32.95)]
HUBS = ["Salem, OR", "Sacramento, CA", "Reno, NV", "Salt Lake City, UT",
        "Spokane, WA", "Denver, CO", "Kansas City, MO", "Chicago, IL",
        "Minneapolis, MN", "Columbus, OH", "Pittsburgh, PA", "Atlanta, GA",
        "Dallas, TX"]
METHOD = {"standard": ("Pinecrest Parcel", 5.95, (3, 6)),
          "express": ("Bluejay Express", 14.95, (1, 2)),
          "international": ("Northstar Global Post", None, (7, 14))}
# (status, count): the order of the 60 ids is shuffled below
PLAN = ([("processing", 8), ("shipped", 14), ("delivered", 26),
         ("returned", 6), ("cancelled", 6)])


def business_day(d: dt.date) -> bool:
    return d.weekday() < 5 and d not in HOLIDAYS


def add_business(d: dt.date, n: int) -> dt.date:
    while n > 0:
        d += dt.timedelta(days=1)
        if business_day(d):
            n -= 1
    return d


def ship_day(placed: dt.date, hour: int) -> dt.date:
    """The 13:00 PT rule of hb-009."""
    if business_day(placed) and hour < 13:
        return placed
    return add_business(placed, 1)


def tracking(rng: random.Random, carrier: str) -> str:
    digits = lambda n: "".join(rng.choice("0123456789") for _ in range(n))
    if carrier == "Pinecrest Parcel":
        return "PP" + digits(10)
    if carrier == "Bluejay Express":
        return "BJX" + digits(9)
    return "NS" + digits(9) + "US"


def pick_items(rng: random.Random, catalog: list[dict], dest: str,
               method: str, clearance: bool) -> list[dict]:
    pool = [p for p in catalog if p["clearance"] == clearance]
    if method != "standard" or dest in FAR_US:  # fuel: ground, lower 48
        pool = [p for p in pool if p["sku"] not in ("ACC-9001", "ACC-9008")]
    if method == "international":
        pool = [p for p in pool if p["sku"] != "PWR-6029"]
    n = 1 if clearance else rng.choice([1, 1, 1, 2, 2, 3])
    chosen = rng.sample(pool, n)
    items = [{"sku": p["sku"], "name": p["name"],
              "qty": 2 if (p["price"] < 30 and rng.random() < 0.4) else 1,
              "price": p["price"]} for p in chosen]
    return sorted(items, key=lambda i: i["sku"])


def make() -> list[dict]:
    rng = random.Random(48201)
    catalog = data.products()
    weights = {p["sku"]: p["weight_g"] for p in catalog}
    statuses = [s for s, n in PLAN for _ in range(n)]
    rng.shuffle(statuses)
    names = set()
    orders = []
    clearance_left = 3  # delivered orders with a final-sale item
    for i, status in enumerate(statuses):
        oid = f"LL-{48201 + i}"
        while True:
            first, last = rng.choice(FIRST), rng.choice(LAST)
            if (first, last) not in names:
                names.add((first, last))
                break
        r = rng.random()
        if r < 0.12:
            method, (dest, zone) = "international", rng.choice(ABROAD)
        elif r < 0.32:
            method, dest, zone = "express", rng.choice(US_CITIES), None
        else:
            method = "standard"
            dest = rng.choice(FAR_US) if rng.random() < 0.05 else \
                rng.choice(US_CITIES)
            zone = None
        if not dest.endswith(("Canada", "Mexico", "Kingdom", "Germany",
                              "Netherlands", "Norway", "Australia",
                              "Japan", "Zealand")):
            dest = dest + ", US"
        clearance = (status == "delivered" and clearance_left > 0
                     and rng.random() < 0.25)
        if clearance:
            clearance_left -= 1
        items = pick_items(rng, catalog, dest.rsplit(", ", 1)[0], method,
                           clearance)
        subtotal = round(sum(it["price"] * it["qty"] for it in items), 2)
        carrier, rate, (dmin, dmax) = METHOD[method]
        if method == "standard":
            shipping = 0.0 if subtotal >= 75 else 5.95
        elif method == "express":
            shipping = 14.95
        else:
            kg = sum(weights[it["sku"]] * it["qty"] for it in items) / 1000
            shipping = round(zone + (8.0 if kg > 5 else 0.0), 2)
        # dates, working back from TODAY by status
        stuck = status == "shipped" and rng.random() < 0.2
        if status == "processing":
            placed = TODAY - dt.timedelta(days=rng.choice([0, 0, 1]))
        elif status == "shipped":
            low, high = (12, 16) if stuck else (
                (8, 12) if method == "international" else (2, 6))
            placed = TODAY - dt.timedelta(days=rng.randint(low, high))
        elif status == "cancelled":
            placed = TODAY - dt.timedelta(days=rng.randint(3, 60))
        elif status == "returned":
            placed = TODAY - dt.timedelta(days=rng.randint(40, 92))
        else:
            low = 26 if method == "international" else 9
            placed = TODAY - dt.timedelta(days=rng.randint(low, 92))
        hour = rng.randint(6, 22)
        order = {"order_id": oid, "customer": f"{first} {last}",
                 "email": f"{first}.{last}@example.com".lower(),
                 "placed": placed.isoformat(),
                 "placed_time": f"{hour:02d}:{rng.choice(['05', '20', '35', '50'])} PT",
                 "status": status, "method": method, "carrier": carrier,
                 "tracking": None, "shipped": None,
                 "estimated_delivery": None, "delivered": None,
                 "returned": None, "cancelled": None, "destination": dest,
                 "items": items, "subtotal": subtotal,
                 "shipping": shipping,
                 "total": round(subtotal + shipping, 2), "events": []}
        if status == "processing":
            orders.append(order)
            continue
        if status == "cancelled":
            order["carrier"] = None
            order["cancelled"] = placed.isoformat()
            orders.append(order)
            continue
        shipped = ship_day(placed, hour)
        order["shipped"] = shipped.isoformat()
        order["tracking"] = tracking(rng, carrier)
        transit = rng.randint(dmin, dmax)
        due = add_business(shipped, transit)
        events = [{"date": shipped.isoformat(), "place": "Quarry Falls, OR",
                   "status": "label_created"}]
        day = shipped
        hubs = rng.sample(HUBS, 3)
        for k in range(1, transit):
            day = add_business(shipped, k)
            if day > TODAY or (stuck and k > 1):
                break
            events.append({"date": day.isoformat(),
                           "place": hubs[(k - 1) % 3],
                           "status": "in_transit"})
        if status == "shipped":
            if due <= TODAY and not stuck:  # late: make it due soon
                due = add_business(TODAY, rng.randint(1, 2))
            order["estimated_delivery"] = due.isoformat()
            if not stuck and len(events) == 1 and shipped < TODAY:
                events.append({"date": add_business(shipped, 1).isoformat(),
                               "place": hubs[0], "status": "in_transit"})
            if not stuck and rng.random() < 0.15:
                events.append({"date": events[-1]["date"],
                               "place": dest.split(", ")[0],
                               "status": "exception",
                               "note": "address problem: unit number "
                                       "missing"})
        else:
            events.append({"date": due.isoformat(),
                           "place": dest.split(", ")[0],
                           "status": "out_for_delivery"})
            events.append({"date": due.isoformat(),
                           "place": dest.split(", ")[0],
                           "status": "delivered"})
            order["delivered"] = due.isoformat()
            if status == "returned":
                back = add_business(due, rng.randint(4, 12))
                order["returned"] = back.isoformat()
        order["events"] = events
        orders.append(order)
    return orders


def main() -> None:
    orders = make()
    out = HERE.parent / "files" / "orders.json"
    out.write_text(json.dumps(orders, indent=1) + "\n", encoding="utf-8",
                   newline="\n")
    counts: dict[str, int] = {}
    for o in orders:
        counts[o["status"]] = counts.get(o["status"], 0) + 1
    print(f"{len(orders)} orders -> {out.name}: {counts}")


if __name__ == "__main__":
    main()
