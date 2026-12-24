"""Make files/tickets/{train,validation,test}.jsonl: 3,000 support
messages of Larch & Lantern, labeled with 8 intents, from the
hand-written grammar in ticket_grammar.txt.

    python make_tickets.py          build, measure the baselines, print

How the set is made hard enough to teach something:
  - each message is built from parts: greeting, an optional context
    sentence (from its own intent's pool or from a neighbor's, so that
    "label" or "refund" appear under several intents), the main ask,
    an optional deadline, an optional second ask, a sign-off;
  - a fifth of the ask frames of every intent are held out of train:
    validation and test also contain phrasings never seen in training;
  - 12% all-lowercase, 8% with one or two typos, 6% with two intents
    (labeled by the main ask), 3% very short;
  - exactly 2% of the train labels are wrong on purpose (noisy=True).
The build measures a TF-IDF + logistic-regression baseline, a
majority-class baseline and a keyword-rule baseline (written to
STATS.json by make_all.py).

The Generator class is shared with make_entities.py: it renders a
template and records the character spans of the entities it writes.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from lantern import data  # noqa: E402

GRAMMAR = HERE / "ticket_grammar.txt"
OUT = HERE.parent / "files" / "tickets"
SEED = 2026
COUNTS = {"shipping": 660, "returns": 540, "refund": 300, "defect": 360,
          "product_question": 480, "order_change": 270, "account": 240,
          "other": 150}  # 22/18/10/12/16/9/8/5 percent of 3,000
SPLIT_SHARE = {"train": 2 / 3, "validation": 2 / 15, "test": 1 / 5}
HELD_EVERY = 0   # if > 0, every n-th ask frame is kept out of train too
P_PARA = 0.30    # validation and test asks from the [para:] paraphrases
P_CONTEXT = 0.55  # a context sentence before (or after) the ask
P_CROSS = 0.5     # ... taken from a neighbor intent's pool
P_FILLER = 0.08
P_DEADLINE = {"shipping": 0.10, "returns": 0.05, "refund": 0.02,
              "defect": 0.12, "product_question": 0.06,
              "order_change": 0.06, "account": 0.0, "other": 0.0}
P_REAL_ORDER = 0.15  # an {order} slot takes one of shop.ORDERS
RATES = {"lower": 0.12, "typo": 0.08, "two": 0.06, "short": 0.03}
NOISE = 0.02
NEIGHBORS = {  # whose context sentences a message of this intent may carry
    "shipping": ["order_change", "refund", "product_question", "account"],
    "returns": ["shipping", "refund", "defect", "product_question"],
    "refund": ["returns", "order_change", "shipping"],
    "defect": ["shipping", "product_question", "refund"],
    "product_question": ["defect", "order_change", "other", "account"],
    "order_change": ["refund", "product_question", "account"],
    "account": ["order_change", "refund", "other"],
    "other": ["product_question", "account", "shipping"],
}
NOISE_TO = {  # the plausible wrong label of a noisy train row
    "shipping": ["order_change", "returns"],
    "returns": ["refund", "defect"],
    "refund": ["returns", "order_change"],
    "defect": ["returns", "product_question"],
    "product_question": ["defect", "other"],
    "order_change": ["shipping", "refund"],
    "account": ["other", "order_change"],
    "other": ["account", "product_question"],
}
ORDER_STATUS = {  # statuses of real orders an intent may refer to
    "shipping": ["shipped", "delivered"], "returns": ["delivered"],
    "refund": ["returned", "cancelled", "delivered"],
    "defect": ["delivered"], "order_change": ["processing"],
    "account": ["delivered", "shipped"],
}
KEYWORDS = {  # the keyword-rule baseline: one list per intent
    "shipping": ["tracking", "delivered", "package", "parcel", "arrive",
                 "arrived", "shipping", "carrier", "transit", "delivery"],
    "returns": ["return", "exchange", "send back", "swap", "label"],
    "refund": ["refund", "charged", "charge", "money", "bank", "card"],
    "defect": ["broke", "broken", "crack", "leak", "stopped", "won't",
               "defect", "warranty", "snapped", "faulty"],
    "product_question": ["does", "which", "recommend", "weight", "stock",
                         "warm", "waterproof", "size"],
    "order_change": ["cancel", "change", "address", "before it ships",
                     "switch"],
    "account": ["account", "password", "log in", "sign in", "points",
                "lantern club", "data", "unsubscribe", "email"],
    "other": ["store", "gift card", "hiring", "discount", "sponsor",
              "website", "thanks"],
}

BRANDS = ("Larch Line", "Cairnway", "Northhollow", "Emberline", "Glowmoss",
          "Brightfen", "Quillwater", "Sablecrest", "Stonebrook")
NOUNS = [("Bowl Set", "bowl set"), ("Cook Set", "cook set"),
         ("Utensil Kit", "utensil kit"), ("Cable Kit", "cable kit"),
         ("Repair Kit", "repair kit"), ("First Aid Kit", "first aid kit"),
         ("Waterproofing Kit", "waterproofing kit"),
         ("Battery Cartridge", "battery cartridge"),
         ("Power Bank", "power bank"), ("Solar Panel", "solar panel"),
         ("Power Station", "power station"), ("Sleeping Bag", "sleeping bag"),
         ("Air Pad", "air pad"), ("Footprint", "footprint"),
         ("Tent", "tent"), ("Shelter", "shelter"), ("Tarp", "tarp"),
         ("Bag", "sleeping bag"), ("Quilt", "quilt"), ("Liner", "liner"),
         ("Pad", "pad"), ("Mattress", "mattress"), ("Pillow", "pillow"),
         ("Daypack", "daypack"), ("Pack", "pack"), ("Vest", "vest"),
         ("Carrier", "carrier"), ("Duffel", "duffel"),
         ("Cover", "rain cover"), ("Boot", "boot"), ("Shoe", "shoe"),
         ("Sandal", "sandal"), ("Slipper", "slipper"),
         ("Runner", "trail runner"), ("Jacket", "jacket"),
         ("Parka", "parka"), ("Midlayer", "fleece"), ("Top", "base layer"),
         ("Bottom", "base layer"), ("Pants", "pants"), ("Socks", "socks"),
         ("Beanie", "beanie"), ("Gloves", "gloves"), ("Hoodie", "hoodie"),
         ("Gaiters", "gaiters"), ("Stove", "stove"), ("System", "stove"),
         ("Grill", "grill"), ("Pot", "pot"), ("Kettle", "kettle"),
         ("Spork", "spork"), ("Mug", "mug"), ("Pan", "pan"),
         ("Press", "coffee press"), ("Sink", "sink"),
         ("Canister", "bear canister"), ("Headlamp", "headlamp"),
         ("Lantern", "lantern"), ("Lights", "string lights"),
         ("Flashlight", "flashlight"), ("Light", "light"),
         ("Cartridge", "cartridge"), ("GPS", "GPS"), ("Radio", "radio"),
         ("Messenger", "messenger"), ("Filter", "filter"),
         ("Pen", "purifier"), ("Tablets", "tablets"),
         ("Bottle", "bottle"), ("Flask", "flask"),
         ("Reservoir", "reservoir"), ("Poles", "trekking poles"),
         ("Chair", "chair"), ("Table", "table"), ("Fuel", "fuel canister"),
         ("Kit", "kit")]
PLURAL = ("Pants", "Socks", "Gloves", "Gaiters", "Poles", "Tablets",
          "Lights")
SIDELINE = ("Fuel", "Tablets", "Cartridge", "Seam Sealer", "First Aid",
            "Repair Kit", "Cable Kit", "Spork", "Utensil", "Bowl Set",
            "Liner", "Rain Cover", "Footprint", "Sit Pad")
"""Products that a generic {product} slot never picks (only a slot that
names them, like {product:~Fuel})."""
RETURN_WORDS = re.compile(r"\b(return|returned|sent|send|back|label|mailed|"
                          r"posted|exchange)\b", re.I)
"""An ask with these words may carry a return-history context ("&")."""
FOOTWEAR = ("Boot", "Shoe", "Sandal", "Slipper")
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
MONTHS = ["September", "October", "November", "December"]
MON3 = {"September": "Sep", "October": "Oct", "November": "Nov",
        "December": "Dec"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
            "Saturday", "Sunday"]
NUMBERS = ["two", "three", "four", "five", "six", "eight", "ten", "3",
           "4", "5", "6", "7", "9", "12"]
COLORS = ["green", "orange", "blue", "gray", "red", "black", "moss green",
          "slate blue"]
TYPOS = {"receive": "recieve", "received": "recieved",
         "delivered": "deliverd", "package": "packge",
         "tracking": "traking", "return": "retrun", "refund": "refnd",
         "please": "plese", "address": "adress", "cancel": "cancle",
         "account": "acount", "password": "pasword", "weeks": "weks",
         "still": "stil", "order": "oder", "arrived": "arived",
         "because": "becuase", "really": "realy", "which": "wich",
         "would": "woud", "shipping": "shiping", "warranty": "waranty",
         "exchange": "exchnage", "where": "wehre", "something": "somthing"}
FORBIDDEN = re.compile(
    r"\b(" + "|".join(MONTHS + WEEKDAYS + ["January", "February", "March",
                                           "April", "June", "July",
                                           "August"]) + r")\b|USD|dollar"
    r"|Pinecrest|Bluejay|Northstar|LL-\d|" + "|".join(BRANDS))


# ------------------------------------------------------------- grammar

def load_grammar(path: Path = GRAMMAR) -> dict[str, list[tuple[str, str]]]:
    """{section: [(template, flag)]}; flag is "", "!", "~" or "*"."""
    out: dict[str, list[tuple[str, str]]] = {}
    section = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not line or line.startswith("#"):
            continue
        m = re.fullmatch(r"\[([a-z_:-]+)\]", line)
        if m:
            section = m.group(1)
            out.setdefault(section, [])
            continue
        flag = line[0] if line[0] in "!~*&" else ""
        text = line[1:] if flag else line
        fixed = re.sub(r"\{[^}]*\}", "", text)
        if FORBIDDEN.search(fixed):
            raise ValueError(f"fixed text names an entity: {line!r}")
        out[section].append((text, flag))
    return out


# ------------------------------------------------------------- products

def _noun(name: str) -> str:
    base = name.replace("(2025 Edition)", "").replace("Women's", "")
    for word, noun in NOUNS:
        if re.search(rf"\b{re.escape(word)}\b", base):
            return noun
    return "item"


def product_forms(p: dict[str, Any]) -> list[str]:
    """The ways a customer writes a product: the catalog name, the
    name without the brand, the model with its number."""
    name = p["name"]
    if p["clearance"]:
        return [name]
    forms = [name]
    rest = name
    for b in BRANDS:
        if name.startswith(b + " "):
            rest = name[len(b) + 1:]
    if rest != name and len(rest.split()) >= 2:
        forms.append(rest)
    bare = re.sub(r" \((2 Pairs|30)\)$", "", rest)
    if bare != rest:
        forms.append(bare)  # "Merino Hiking Socks"
    words = bare.split()
    for k in range(len(words) - 1, 0, -1):
        if words[k] in ("Tent", "Stove", "Headlamp", "Pack", "Lantern",
                        "Daypack", "Bag", "Boot", "Footprint"):
            if words[k] == "Bag" and words[k - 1] == "Sleeping":
                k -= 1
            short = " ".join(words[:k])
            if re.search(r"\d", short) and len(short.split()) >= 2:
                forms.append(short)
            break
    out = []
    for f in forms:
        if f.split()[-1] in FOOTWEAR:
            f = f + "s"  # customers write "the Summit Waterproof Boots"
        out.append(f)
    return out


def matches(p: dict[str, Any], constraint: str | None) -> bool:
    """Does product p satisfy "tents|~Filter|packs&~Larch Line"?"""
    if not constraint:
        return True
    for alt in constraint.split("|"):
        ok = True
        for term in alt.split("&"):
            if term.startswith("~"):
                ok &= term[1:].lower() in p["name"].lower()
            else:
                ok &= p["category"] == term
        if ok:
            return True
    return False


# ---------------------------------------------------------- generator

class Generator:
    """Renders templates for one message at a time, with entity spans.

    begin() starts a message (choosing its product, order, carrier and
    dates lazily); render(template) returns (text, spans) where spans
    are (start, end, type) for ORDER, PRODUCT, DATE, MONEY, CARRIER.
    """

    def __init__(self, rng: random.Random, grammar: dict, products:
                 list[dict], orders: list[dict], max_tokens: int = 99,
                 exclude: set[str] | None = None,
                 only: set[str] | None = None) -> None:
        self.rng = rng
        self.g = grammar
        self.orders = orders
        self.max_tokens = max_tokens
        self.products = [p for p in products
                         if (not exclude or p["name"] not in exclude)
                         and (only is None or p["name"] in only)]
        self.state: dict[str, Any] = {}

    # one message
    def begin(self, intent: str, constraint: str | None,
              wants_order: bool) -> None:
        rng = self.rng
        st: dict[str, Any] = {"intent": intent, "order": None,
                              "order_text": None, "product": None}
        real = None
        if wants_order and intent in ORDER_STATUS and \
                rng.random() < P_REAL_ORDER:
            pool = []
            for o in self.orders:
                if o["status"] not in ORDER_STATUS[intent]:
                    continue
                items = [i for i in o["items"] if any(
                    p["name"] == i["name"] and matches(p, constraint)
                    for p in self.products)]
                if items:
                    pool.append((o, items))
            if pool:
                real, items = rng.choice(pool)
                name = rng.choice(items)["name"]
                st["product"] = next(p for p in self.products
                                     if p["name"] == name)
        if st["product"] is None:
            named = re.findall(r"~([^|&]+)", constraint or "")
            cands = [p for p in self.products if matches(p, constraint)
                     and not any(x in p["name"] and not any(
                         x in n or n in x for n in named) for x in SIDELINE)]
            st["product"] = rng.choice(cands or self.products)
        st["real"] = real
        self.state = st

    def _product(self) -> dict[str, Any]:
        st = self.state
        p = st["product"]
        if "form" not in st:
            forms = [f for f in product_forms(p)
                     if len(data.tokenize(f)) <= self.max_tokens]
            if not forms:
                forms = [p["name"]]
            w = [0.45, 0.4, 0.15][: len(forms)]
            st["form"] = self.rng.choices(forms, weights=w)[0]
            name = p["name"]
            st["plural"] = (st["form"].endswith(("Boots", "Shoes",
                                                  "Sandals", "Slippers"))
                            or any(re.search(rf"\b{w}\b", name)
                                   for w in PLURAL))
            noun = _noun(name)
            if st["form"].endswith(("Boots", "Shoes", "Sandals",
                                    "Slippers")):
                noun = noun + "s"
            st["noun"] = noun
        return p

    def _order(self) -> tuple[str, str]:
        st = self.state
        if st["order"] is None:
            if st["real"] is not None:
                oid = st["real"]["order_id"]
            else:
                while True:
                    n = self.rng.choice([self.rng.randint(41000, 48199),
                                         self.rng.randint(48300, 49999)])
                    oid = f"LL-{n}"
                    if oid not in {o["order_id"] for o in self.orders}:
                        break
            r = self.rng.random()
            text = oid if r < 0.85 else (oid.replace("-", "") if r < 0.93
                                         else oid[3:])
            st["order"], st["order_text"] = oid, text
        return st["order"], st["order_text"]

    def _carrier(self) -> str:
        st = self.state
        if "carrier" not in st:
            real = st["real"]
            if real is not None and real.get("carrier"):
                full = real["carrier"]
            else:
                full = self.rng.choices(
                    ["Pinecrest Parcel", "Bluejay Express",
                     "Northstar Global Post"], weights=[55, 28, 17])[0]
            st["carrier_full"] = full
            st["carrier"] = full if self.rng.random() < 0.85 \
                else full.split()[0]
        return st["carrier"]

    def _tracking(self) -> str:
        st = self.state
        if "tracking" not in st:
            real = st["real"]
            if real is not None and real.get("tracking"):
                st["tracking"] = real["tracking"]
            else:
                self._carrier()
                full = st["carrier_full"]
                d = lambda n: "".join(self.rng.choice("0123456789")
                                      for _ in range(n))
                st["tracking"] = ("PP" + d(10) if full.startswith("Pine")
                                  else "BJX" + d(9) if full.startswith("Blue")
                                  else "NS" + d(9) + "US")
        return st["tracking"]

    def _money(self, value: float) -> str:
        r = self.rng.random()
        whole = abs(value - round(value)) < 1e-9
        if r < 0.6:
            return f"USD {value:,.2f}"
        if r < 0.85:
            return (f"{int(round(value))} dollars" if whole
                    else f"{value:.2f} dollars")
        return f"USD {int(round(value))}" if whole else f"USD {value:.2f}"

    def _date(self, future: bool = False) -> tuple[str, str]:
        """(preposition, date text)."""
        rng = self.rng
        r = rng.random()
        if r < 0.35:
            day = rng.choice(WEEKDAYS[:6])
            kind = rng.random()
            if future:
                return ("", f"this {day}") if kind < 0.3 else \
                    (("", f"next {day}") if kind < 0.5 else ("on ", day))
            return ("", f"last {day}") if kind < 0.45 else ("on ", day)
        month = "December" if future else rng.choice(MONTHS[:3])
        d = rng.randint(1, 28 if not future else 23)
        if r < 0.6:
            return "on ", f"{month} {d}"
        if r < 0.72:
            suffix = {1: "st", 2: "nd", 3: "rd", 21: "st", 22: "nd",
                      23: "rd"}.get(d, "th")
            return "on ", f"{month} {d}{suffix}"
        if r < 0.84:
            return "on ", f"{MON3[month]} {d}"
        m = MONTHS.index(month) + 9
        return "on ", f"{m}/{d:02d}"

    def slot(self, name: str) -> tuple[str, str | None, int, int]:
        """(text, entity type or None, span start, span end in text)."""
        rng = self.rng
        st = self.state
        key, _, cons = name.partition(":")
        if key == "product":
            self._product()
            t = st["form"]
            st["named"] = True
            return t, "PRODUCT", 0, len(t)
        if key in ("item", "It", "it", "them", "Is", "is", "was", "has",
                   "Does", "does"):
            self._product()
            pl = st["plural"]
            words = {"item": st["noun"], "It": "They" if pl else "It",
                     "it": "they" if pl else "it",
                     "them": "them" if pl else "it",
                     "Is": "Are" if pl else "Is", "is": "are" if pl else "is",
                     "was": "were" if pl else "was",
                     "has": "have" if pl else "has",
                     "Does": "Do" if pl else "Does",
                     "does": "do" if pl else "does"}
            return words[key], None, 0, 0
        if key == "order":
            _, text = self._order()
            return text, "ORDER", 0, len(text)
        if key in ("date", "dateb", "fdate"):
            prep, d = self._date(future=key == "fdate")
            if key == "dateb":
                prep = ""
            return prep + d, "DATE", len(prep), len(prep) + len(d)
        if key == "price":
            t = self._money(self._product()["price"])
            return t, "MONEY", 0, len(t)
        if key == "fee":
            t = self._money(rng.choice([6.95, 6.95, 5.95, 14.95]))
            return t, "MONEY", 0, len(t)
        if key == "total":
            real = st["real"]
            if "total" not in st:  # one total per message
                if real is not None:
                    value = real["total"]
                else:
                    price = self._product()["price"]
                    value = price + (0.0 if price >= 75 else 5.95)
                    if rng.random() < 0.3:
                        value += rng.choice([14.95, 22.0, 39.0, 54.0])
                st["total"] = round(value, 2)
            t = self._money(st["total"])
            return t, "MONEY", 0, len(t)
        if key == "carrier":
            t = self._carrier()
            return t, "CARRIER", 0, len(t)
        if key == "tracking":
            return self._tracking(), None, 0, 0
        if key == "days":
            return rng.choice(NUMBERS), None, 0, 0
        if key == "weeks":
            return rng.choice(["two", "three", "four", "2", "3"]), None, 0, 0
        if key in ("symptom", "fit", "topic"):
            p = self._product()
            noun = st["noun"].replace(" ", "-")
            pool = (self.g.get(f"{key}:{noun}")
                    or self.g.get(f"{key}:{p['category']}")
                    or self.g[f"{key}:tents"])
            text, _ = rng.choice(pool)
            sub, _ = self.render(text)
            return sub, None, 0, 0
        if key == "place":
            return rng.choice(self.g["place"])[0], None, 0, 0
        if key in ("size", "size2"):
            p = self._product()
            if p["category"] == "boots":
                if "size" not in st:
                    st["size"] = rng.choice(range(16, 25)) / 2
                v = st["size"] + (0.5 if key == "size2" else 0)
                return f"{v:g}", None, 0, 0
            sizes = ["small", "medium", "large", "XL"]
            if "size" not in st:
                st["size"] = rng.randrange(3)
            return sizes[st["size"] + (1 if key == "size2" else 0)], None, 0, 0
        if key == "color":
            return rng.choice(COLORS), None, 0, 0
        if key == "email":
            first = st.setdefault("first", rng.choice(FIRST))
            last = st.setdefault("last", rng.choice(LAST))
            return f"{first}.{last}@example.com".lower(), None, 0, 0
        raise KeyError(f"unknown slot {{{name}}}")

    def render(self, template: str) -> tuple[str, list[tuple[int, int, str]]]:
        out = ""
        spans: list[tuple[int, int, str]] = []
        pos = 0
        for m in re.finditer(r"\{([^}]+)\}", template):
            out += template[pos:m.start()]
            text, etype, a, b = self.slot(m.group(1))
            if etype:
                spans.append((len(out) + a, len(out) + b, etype))
            out += text
            pos = m.end()
        out += template[pos:]
        return out, spans


def constraint_of(template: str) -> str | None:
    m = re.search(r"\{product:([^}]+)\}", template)
    return m.group(1) if m else None


def join(parts: list[tuple[str, list]], sep: str = " ") -> tuple[str, list]:
    text = ""
    spans: list[tuple[int, int, str]] = []
    for t, sp in parts:
        if not t:
            continue
        if text:
            text += sep
        spans.extend((a + len(text), b + len(text), e) for a, b, e in sp)
        text += t
    return text, spans


def sentences(text: str) -> int:
    return len(re.findall(r"[.!?]+(?=\s|$)", text))


def add_typos(rng: random.Random, text: str, spans: list, n: int
              ) -> tuple[str, list]:
    """One or two typos in words outside the entity spans."""
    for _ in range(n):
        words = [m for m in re.finditer(r"[A-Za-z']{4,}", text)
                 if not any(a < m.end() and m.start() < b
                            for a, b, _ in spans)]
        if not words:
            break
        m = rng.choice(words)
        w = m.group()
        low = w.lower()
        if low in TYPOS and rng.random() < 0.7:
            new = TYPOS[low]
            new = new.capitalize() if w[0].isupper() else new
        else:
            i = rng.randrange(1, len(w) - 1)
            op = rng.random()
            if op < 0.4:
                new = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op < 0.75:
                new = w[:i] + w[i + 1:]
            else:
                new = w[:i] + w[i] + w[i:]
        if new == w:
            continue
        delta = len(new) - len(w)
        text = text[:m.start()] + new + text[m.end():]
        spans = [(a + delta if a >= m.end() else a,
                  b + delta if b >= m.end() else b, e) for a, b, e in spans]
    return text, spans


def compose(gen: Generator, intent: str, channel: str, flags: set[str],
            held: set[str], split: str, extra: tuple[str, ...] = ()
            ) -> tuple[str, list, dict]:
    """One message of an intent: (text, spans, info). extra: templates
    added after the ask (make_entities.py adds detail sentences)."""
    rng = gen.rng
    g = gen.g
    info: dict[str, Any] = {"priority": "normal"}
    if intent in ("product_question", "other"):
        info["priority"] = "low"
    if "short" in flags:
        tpl, flag = rng.choice(g[f"short:{intent}"])
        gen.begin(intent, constraint_of(tpl), "{order}" in tpl)
        text, spans = gen.render(tpl)
        return text, spans, info
    asks = g[f"ask:{intent}"]
    if split != "train" and rng.random() < P_PARA:
        pool = g[f"para:{intent}"]  # other words, never seen in train
        info["para"] = True
    else:
        pool = [a for a in asks if split != "train" or a[0] not in held]
    ask, ask_flag = rng.choice(pool)
    chosen = [(ask, ask_flag)]
    context = None
    if rng.random() < P_CONTEXT:
        lines = g[f"context:{intent}"]
        if rng.random() < P_CROSS:
            src = rng.choice(NEIGHBORS[intent])
            sends_back = bool(RETURN_WORDS.search(ask))
            lines = [c for c in g[f"context:{src}"] if c[1] != "*"
                     and (c[1] != "&" or sends_back)] or lines
        context = rng.choice(lines)
        chosen.append(context)
    filler = rng.choice(g["filler"]) if rng.random() < P_FILLER else None
    deadline = (rng.choice(g["deadline"])
                if rng.random() < P_DEADLINE[intent] else None)
    second = None
    if "two" in flags:
        other = rng.choice([x for x in COUNTS if x != intent])
        second = rng.choice(g[f"second:{other}"])
    wants_order = any("{order}" in t for t, _ in chosen)
    gen.begin(intent, constraint_of(ask), wants_order)
    body: list[tuple[str, list]] = []
    if filler:
        body.append(gen.render(filler[0]))
    rendered_ask = gen.render(ask)
    if context is not None:
        rc = gen.render(context[0])
        body.extend([rc, rendered_ask] if rng.random() < 0.7
                    else [rendered_ask, rc])
    else:
        body.append(rendered_ask)
    if callable(extra):
        extra = extra(intent, ask)
    body.extend(gen.render(t) for t in extra)
    if deadline:
        body.append(gen.render(deadline[0]))
    if second:
        body.append(gen.render(second[0]))
    flags_seen = [f for _, f in chosen] + ([filler[1]] if filler else [])
    if "!" in flags_seen or deadline:
        info["priority"] = "urgent"
    elif "~" in flags_seen:
        info["priority"] = "low"
    # greeting and sign-off by channel
    head: list[tuple[str, list]] = []
    tail: list[tuple[str, list]] = []
    first = gen.state.setdefault("first", rng.choice(FIRST))
    last = gen.state.setdefault("last", rng.choice(LAST))
    if channel == "email":
        if rng.random() < 0.85:
            head.append((rng.choice(g["greet:email"])[0], []))
        r = rng.random()
        if r < 0.45:
            tail.append((f"{rng.choice(g['thanks'])[0]} {first}", []))
        elif r < 0.7:
            tail.append((f"{rng.choice(g['thanks'])[0]} {first} {last}", []))
        elif r < 0.85:
            tail.append((first, []))
    elif channel == "chat":
        if rng.random() < 0.3:
            head.append((rng.choice(g["greet:chat"])[0], []))
    else:
        if rng.random() < 0.2:
            head.append((rng.choice(g["greet:form"])[0], []))
        if rng.random() < 0.5:
            tail.append((f"{first} {last}", []))
    text, spans = join(head + body + tail)
    return text, spans, info


def make_messages(seed: int = SEED) -> list[dict[str, Any]]:
    """The 3,000 tickets with their splits (labels before noise)."""
    rng = random.Random(seed)
    grammar = load_grammar()
    products = data.products()
    orders = json.loads((HERE.parent / "files" / "orders.json")
                        .read_text(encoding="utf-8"))
    gen = Generator(rng, grammar, products, orders)
    held = set()
    for intent in COUNTS:
        asks = grammar[f"ask:{intent}"]
        if HELD_EVERY > 0:
            held |= {t for i, (t, _) in enumerate(asks)
                     if i % HELD_EVERY == HELD_EVERY - 1}
    plan = []  # (intent, split, flags)
    quota = {}  # exact totals (90 short, 180 two-intent, ...) by largest
    for name, rate in RATES.items():  # remainder over the intents
        raw = {i: n * rate for i, n in COUNTS.items()}
        k = {i: int(v) for i, v in raw.items()}
        rest = round(sum(COUNTS.values()) * rate) - sum(k.values())
        for i in sorted(raw, key=lambda i: -(raw[i] - k[i]))[:rest]:
            k[i] += 1
        quota[name] = k
    for intent, n in COUNTS.items():
        n_split = {"train": round(n * 2 / 3), "test": round(n / 5)}
        n_split["validation"] = n - n_split["train"] - n_split["test"]
        splits = [s for s, k in n_split.items() for _ in range(k)]
        rng.shuffle(splits)
        flags: list[set[str]] = [set() for _ in range(n)]
        order = list(range(n))
        for name in ("short", "two", "typo", "lower"):
            rng.shuffle(order)
            k = quota[name][intent]
            pick = [i for i in order if "short" not in flags[i]][:k]
            for i in pick:
                flags[i].add(name)
        plan.extend((intent, s, f) for s, f in zip(splits, flags))
    rng.shuffle(plan)
    seen: set[str] = set()
    rows = []
    for intent, split, flags in plan:
        for _ in range(200):
            channel = rng.choices(["email", "chat", "form"],
                                  weights=[45, 30, 25])[0]
            if "lower" in flags and rng.random() < 0.5:
                channel = "chat"
            text, spans, info = compose(gen, intent, channel, flags, held,
                                        split)
            if "typo" in flags:
                text, spans = add_typos(rng, text, spans,
                                        rng.choice([1, 1, 2]))
            if "lower" in flags or ("short" in flags and
                                    rng.random() < 0.7):
                text = text.lower()
            words = len(text.split())
            if "short" in flags:
                ok = 2 <= words <= 7
            else:
                ok = 8 <= words <= 90 and 1 <= sentences(text) <= 5
            key = " ".join(text.lower().split())
            if ok and key not in seen:
                break
        else:
            raise RuntimeError(f"cannot make a {intent} message")
        seen.add(key)
        st = gen.state
        rows.append({"text": text, "label": intent,
                     "priority": info["priority"],
                     "order_id": st["order"],
                     "product": st["product"]["name"] if st.get("named")
                     else None,
                     "channel": channel, "split": split,
                     "flags": sorted(flags | ({"para"} if info.get("para")
                                              else set()))})
    for i, r in enumerate(rows, 1):
        r["id"] = f"T-{i:05d}"
    return rows


def add_noise(rows: list[dict], seed: int = SEED) -> None:
    """Exactly 2% of the train labels replaced by a neighbor intent."""
    rng = random.Random(seed + 1)
    for r in rows:
        r["noisy"] = False
    for intent in COUNTS:
        train = [r for r in rows if r["split"] == "train"
                 and r["label"] == intent]
        k = round(len(train) * NOISE)
        for r in rng.sample(train, k):
            r["label"] = rng.choice(NOISE_TO[intent])
            r["noisy"] = True


# ---------------------------------------------------------- baselines

def keyword_rule(text: str) -> str:
    """The keyword baseline: the intent with the most keyword hits."""
    low = text.lower()
    best, hits = "other", 0
    for intent in data.LABELS:
        n = sum(low.count(k) for k in KEYWORDS[intent])
        if n > hits:
            best, hits = intent, n
    return best


def baselines(rows: list[dict]) -> dict[str, Any]:
    """TF-IDF + logistic regression, majority class and keyword rule,
    trained on train and measured on test."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    y_test = [r["label"] for r in test]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    x_train = vec.fit_transform([r["text"] for r in train])
    clf = LogisticRegression(max_iter=1000)  # default strength (alpha=1)
    clf.fit(x_train, [r["label"] for r in train])
    pred = list(clf.predict(vec.transform([r["text"] for r in test])))
    labels = list(data.LABELS)
    per = f1_score(y_test, pred, labels=labels, average=None)
    majority = Counter(r["label"] for r in train).most_common(1)[0][0]
    maj_pred = [majority] * len(test)
    kw_pred = [keyword_rule(r["text"]) for r in test]
    para = [i for i, r in enumerate(test) if "para" in r.get("flags", [])]
    try:  # scikit-learn 1.10 names the strength alpha (= 1 / C)
        strong = LogisticRegression(max_iter=1000, alpha=0.1)
    except TypeError:
        strong = LogisticRegression(max_iter=1000, C=10.0)
    strong.fit(x_train, [r["label"] for r in train])
    strong_pred = strong.predict(vec.transform([r["text"] for r in test]))
    return {
        "tfidf_logreg": {
            "settings": "TfidfVectorizer(ngram_range=(1, 2), "
                        "sublinear_tf=True) + LogisticRegression("
                        "max_iter=1000), fit on train, scored on test",
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
            "test_paraphrases": len(para),
            "accuracy_on_paraphrases": round(sum(
                pred[i] == y_test[i] for i in para) / max(1, len(para)), 4),
            "accuracy_alpha_0.1": round(accuracy_score(y_test, strong_pred),
                                        4),
            "f1": {k: round(float(v), 4) for k, v in zip(labels, per)},
            "confusion": {"labels": labels,
                          "matrix": confusion_matrix(
                              y_test, pred, labels=labels).tolist()},
        },
        "majority": {"label": majority,
                     "accuracy": round(accuracy_score(y_test, maj_pred), 4),
                     "macro_f1": round(f1_score(y_test, maj_pred,
                                                average="macro",
                                                zero_division=0), 4)},
        "keyword_rule": {"keywords": KEYWORDS,
                         "accuracy": round(accuracy_score(y_test, kw_pred), 4),
                         "macro_f1": round(f1_score(y_test, kw_pred,
                                                    average="macro"), 4)},
    }


def build() -> tuple[list[dict], dict[str, Any]]:
    """Make, add noise, write the three files; return rows and stats."""
    rows = make_messages()
    add_noise(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    for split in data.SPLITS:
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8",
                  newline="\n") as f:
            for r in rows:
                if r["split"] == split:
                    rec = {k: r[k] for k in ("id", "text", "label",
                                             "priority", "order_id",
                                             "product", "channel", "noisy")}
                    f.write(json.dumps(rec, ensure_ascii=True) + "\n")
    stats = {
        "count": len(rows),
        "splits": dict(Counter(r["split"] for r in rows)),
        "labels": dict(Counter(r["label"] for r in rows)),
        "labels_test": dict(Counter(r["label"] for r in rows
                                    if r["split"] == "test")),
        "priority": dict(Counter(r["priority"] for r in rows)),
        "channel": dict(Counter(r["channel"] for r in rows)),
        "noisy_train": sum(r["noisy"] for r in rows),
        "flags": {k: sum(k in r["flags"] for r in rows)
                  for k in ("lower", "typo", "two", "short")},
        "words": _lengths([len(r["text"].split()) for r in rows]),
        "with_order_id": sum(r["order_id"] is not None for r in rows),
        "with_real_order": sum(r["order_id"] is not None and
                               r["order_id"].startswith("LL-482") and
                               48201 <= int(r["order_id"][3:]) <= 48260
                               for r in rows),
        "with_product": sum(r["product"] is not None for r in rows),
        "ask_frames": {i: len(load_grammar()[f"ask:{i}"]) for i in COUNTS},
        "held_out_frames_every": HELD_EVERY,
    }
    stats["baselines"] = baselines(rows)
    return rows, stats


def _lengths(xs: list[int]) -> dict[str, float]:
    xs = sorted(xs)
    return {"min": xs[0], "median": xs[len(xs) // 2], "max": xs[-1],
            "mean": round(sum(xs) / len(xs), 1)}


if __name__ == "__main__":
    _, s = build()
    b = s.pop("baselines")
    print(json.dumps(s, indent=1))
    t = b["tfidf_logreg"]
    print("tfidf+logreg acc", t["accuracy"], "macro-F1", t["macro_f1"])
    print(" f1", t["f1"])
    for lab, row in zip(t["confusion"]["labels"], t["confusion"]["matrix"]):
        print(f"  {lab:17s}", row)
    print("majority", b["majority"])
    print("keyword", b["keyword_rule"]["accuracy"],
          b["keyword_rule"]["macro_f1"])
