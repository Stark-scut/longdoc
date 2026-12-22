"""DocScope scalar reward v2. Full-string parsing, exact arithmetic, no judge."""

import json
import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction

from .reward import number, score_response, swift_reward

NUM = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
CURRENCY = {
    "$": "dollar",
    "dollars": "dollar",
    "dollar": "dollar",
    "us$": "USD",
    "usd": "USD",
    "us dollars": "USD",
    "us dollar": "USD",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "pounds": "GBP",
    "yen": "JPY",
    "jpy": "JPY",
    "sek": "SEK",
    "krónur": "ISK",
    "isk": "ISK",
    "chf": "CHF",
    "vnd": "VND",
    "rs.": "Rs",
    "rs": "Rs",
    "rupees": "Rs",
    "php": "PHP",
    "nis": "NIS",
    "u.shs": "UGX",
    "ugx": "UGX",
}
SCALES = {
    "k": 1000,
    "thous.": 1000,
    "thousand": 1000,
    "thousands": 1000,
    "(000)": 1000,
    "(in thousands)": 1000,
    "million": 10**6,
    "millions": 10**6,
    "mn": 10**6,
    "billion": 10**9,
    "billions": 10**9,
    "bn": 10**9,
}
UNITS = {}


def register(unit, multiplier, names):
    for alias in names.split("|"):
        UNITS[alias] = (unit, multiplier)


register("seconds", 1, "s|sec|second|seconds")
register("seconds", 60, "min|minute|minutes")
register("seconds", 3600, "hr|hour|hours")
register("seconds", 86400, "day|days")
register("months", 1, "month|months")
register("months", 12, "year|years|years old|year old|yrs")
register("mm", 1, "mm|millimeters")
register("mm", 10, "cm|centimeters")
register("mm", 1000, "m|meters|metres")
register("mm", Fraction(127, 5), "in|inch|inches")
register("bp", 100, "pp|percentage point|percentage points|percentage points increase")
register("bp", 1, "bp|bps|basis point|basis points")
register("percent", 1, "%|percent|percent of gdp|% of gdp")
register("dollar", Fraction(1, 100), "cents|cent|¢")
register("GBP", Fraction(1, 100), "p|pence")
register("amps", 1, "a|amps|amperes")
register("mg/Nm3", 1, "mg/nm3")
register("mg/m3", 1, "mg/m3")
register("m3", 1, "m3")
register("pages/min", 1, "pages per minute|pages/min|ppm (pages per minute)")
register("MB/s", 1, "mb per second|mb/s")
register("MB", 1, "mbytes|mb|megabytes")
for unit in (
    "bar",
    "db",
    "ktoe",
    "students per slt member",
    "us gallons",
    "bales",
    "groups",
    "cases",
    "jobs",
    "pages",
    "admissions",
    "miles",
):
    register(unit, 1, unit)


def alternatives(values):
    return "|".join(re.escape(k) for k in sorted(values, key=len, reverse=True))


CUR, SCALE = alternatives(CURRENCY), alternatives(SCALES)
SCALAR = re.compile(rf"([+-]?)\s*({CUR})?\s*([+-]?)\s*({NUM})\s*(.*)", re.IGNORECASE)


@dataclass(frozen=True)
class Quantity:
    value: Fraction
    unit: str
    factor: Fraction
    suffix: str

    def same(self, other):
        return self.unit == other.unit and self.value == other.value


def amount(n):
    return Fraction(n.replace(",", ""))


def parse(text):
    if not isinstance(text, str) or not 0 < len(text) <= 160:
        return None
    s = " ".join(
        unicodedata.normalize("NFKC", text.replace("Â³", "³")).replace("−", "-").split()
    )
    s = re.sub(
        r"^(?:approximately |approx\.? |≈\s*)", "", s, flags=re.IGNORECASE
    ).removesuffix(".")
    if not s:
        return None
    duration = re.fullmatch(
        r"([0-9]+) minutes?(?: and)? ([0-9]+) seconds?", s, re.IGNORECASE
    )
    if duration:
        m, t = map(int, duration.groups())
        return Quantity(60 * m + t, "seconds", 1, "") if t < 60 else None
    # Accounting negatives. Parentheses around a trailing scale, e.g. (000), stay intact.
    wrapped = re.fullmatch(r"\(([^()]+)\)", s)
    if wrapped and not re.fullmatch(NUM, wrapped[1]):
        val = parse(wrapped[1])
        if (
            not val
            or val.unit not in CURRENCY.values()
            or re.search(r"[+-]", wrapped[1])
        ):
            return None
        return Quantity(-val.value, val.unit, val.factor, val.suffix)
    accounting = re.fullmatch(rf"\(({NUM})\)\s*(.*)", s)
    if accounting:
        s = (
            "-" + accounting[1] + " " + accounting[2]
            if accounting[2]
            else "-$" + accounting[1]
        )
    match = SCALAR.fullmatch(s)
    if not match:
        return None
    sign, cur, inner, n, suffix = match.groups()
    if inner and (not cur or sign):
        return None
    v = amount(n) * (-1 if (sign or inner) == "-" else 1)
    unit = CURRENCY.get((cur or "").lower())
    factor = 1
    tail = suffix.lower()
    if suffix == "Mm3":
        if cur:
            return None
        unit, factor = "m3", 10**6
    elif tail == "nis (in 2013 prices)":
        if cur:
            return None
        unit = "NIS"
    elif tail == "m" and (cur or suffix == "M"):
        factor = 10**6
    elif suffix == "B" or (cur and tail == "b"):
        factor = 10**9
    elif tail in UNITS:
        if cur or (
            tail in ("mb", "mb/s", "mb per second") and not suffix.startswith("MB")
        ):
            return None
        unit, factor = UNITS[tail]
    elif tail in SCALES:
        factor = SCALES[tail]
    elif tail:
        if cur:
            return None
        post = re.fullmatch(rf"({CUR})(?:\s*({SCALE}|m))?", tail)
        pre = re.fullmatch(rf"({SCALE}|m)\s*(?:of )?({CUR}|bales)", tail)
        if post:
            name, scale = post.groups()
        elif pre:
            scale, name = pre.groups()
        else:
            return None
        unit = CURRENCY.get(name, name)
        factor = 10**6 if scale == "m" else SCALES.get(scale, 1)
    if accounting and unit not in CURRENCY.values():
        return None
    return Quantity(v * factor, unit or "number", factor, tail)


def targets(gold):
    # Only the printed equivalents are allowed; don't round arbitrary predictions.
    pair = re.fullmatch(rf"({NUM} mm) \(({NUM} in)\)", gold.strip())
    vals = [parse(x) for x in (pair.groups() if pair else [gold])]
    if any(x is None for x in vals):
        raise ValueError(f"Unrecognized quantity reference: {gold!r}")
    return vals


def equivalent(answer, gold, question=""):
    refs = targets(gold)
    if not isinstance(answer, str):
        return False
    if answer.strip() == gold.strip():
        return True
    pred = parse(answer)
    if pred is None:
        return False
    if any(x.same(pred) for x in refs):
        return True
    # Unmarked currency amounts may match the full base value. Missing
    # multipliers must be specified in the question. Reject conflicting units.
    if pred.unit != "number":
        return False
    # "15 million" and "$15 million" have the same scale. A different
    # explicit currency is never stripped. Cents/pence need their own units.
    if any(
        x.unit in CURRENCY.values() and x.factor >= 1 and pred.value == x.value
        for x in refs
    ):
        return True
    if number(answer) is None:
        return False
    q = " ".join(unicodedata.normalize("NFKC", question).lower().split())
    for x in refs:
        if (
            x.unit in ("jobs", "cases", "pages", "admissions", "groups")
            and pred.value == x.value
        ):
            return True
        if (
            x.unit == "months"
            and "age" in q.split()
            and x.suffix == "years old"
            and pred.value * 12 == x.value
        ):
            return True
        if x.factor in (1000, 10**6, 10**9) and (
            x.unit in CURRENCY.values() or x.unit == "number"
        ):
            label = {
                1000: r"thousands?|keur",
                10**6: r"millions?|€m|eurm|\$m|mn",
                10**9: r"billions?|bn",
            }[x.factor]
            if (
                re.search(
                    r"(?:\bin\s+|\(\s*)(?:(?:usd|eur|jpy|euros?|yen|dollars?|\$|€)\s*\(?\s*)?(?:"
                    + label
                    + r")(?!\w)",
                    q,
                )
                and pred.value * x.factor == x.value
            ):
                return True
            continue
        suffix = x.suffix.removesuffix(" increase").removesuffix(" old")
        if suffix in ("", "m", "m3", "(000)", "(in thousands)"):
            continue
        aliases = [suffix]
        if suffix == "s":
            aliases += ["seconds"]
        if suffix == "a":
            aliases += ["amperes", "amps"]
        if suffix in ("a", "s", "p"):
            aliases.remove(suffix)
        if suffix.endswith("s") and len(suffix) > 2 and suffix not in ("bps", "mb/s"):
            aliases.append(suffix[:-1])
        if suffix in ("year", "hour", "second", "minute", "month", "day"):
            aliases.append(suffix + "s")
        if (
            any(
                re.search(r"(?<!\w)" + re.escape(key) + r"(?!\w)", q) for key in aliases
            )
            and x.value == pred.value * x.factor
        ):
            return True
    return False


def solution(question, gold):
    return json.dumps({"question": question, "gold": gold}, ensure_ascii=False)


def quantity_reward(text, ref):
    data = json.loads(ref)
    gold = data["gold"]
    if number(gold) is not None:
        return swift_reward(text, gold)
    if isinstance(text, str):
        text = text.removeprefix("<think>\n\n</think>\n\n")
    return score_response(text, lambda x: equivalent(x, gold, data["question"]))
