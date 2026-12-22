"""Deterministic MMProLong atomic reference inference and comparison.

Only a non-exact text match may return None (request a semantic judgment).
Unknown reference syntax raises ValueError. Invalid predictions score False.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from decimal import Decimal
from fractions import Fraction

# Each canonical unit maps to its dimension and an exact multiplier. There
# are deliberately no conversions between percent, percentage point and ratio.
_UNITS: dict[str, tuple[str, Fraction]] = {}
_NAMES: dict[str, str] = {}


def _unit(name, *aliases, dimension=None, scale=1):
    _UNITS[name] = (dimension or name, Fraction(scale))
    for alias in (name, *aliases):
        if alias in _NAMES:
            raise ValueError(alias)
        _NAMES[alias] = name


_unit("number")
_unit("count")
_unit("percent", "%", "percentage", "per cent")
_unit("percentage_point", "pp", "p.p.", "percentage point", "percentage points")
_unit("basis_point", "basis point", "basis points", "bps")
_unit("USD", "$", "US$", "US $", "US dollars", "dollar", "dollars")
_unit("EUR", "€", "euro", "euros")
_unit("GBP", "£")
_unit("CNY", "yuan")
_unit("°C", "degrees Celsius", "degree Celsius", "℃")
_unit("K", "kelvin", "kelvins")
_unit("°", "degree", "degrees")
_unit("s", "sec", "second", "seconds")
_unit("ms", "millisecond", "milliseconds", dimension="s", scale="0.001")
_unit("min", "minute", "minutes", dimension="s", scale=60)
_unit("h", "hour", "hours", dimension="s", scale=3600)
_unit("day", "days", dimension="s", scale=86400)
_unit("week", "weeks", dimension="s", scale=604800)
_unit("month", "months")
_unit("year", "years")
_unit("bp", "base pair", "base pairs")  # genetics, never assume finance
_unit("°C^-1", "°C⁻¹")
_unit("erg s^-1 cm^-2 Å^-1", "erg s⁻¹ cm⁻² Å⁻¹")
_unit("W/m^3 K", "W/m³ K")
_unit("mg/kg", "mg·kg⁻¹", "mg kg⁻¹")
_unit("mg/g", "mg·g⁻¹", "mg g⁻¹")
_unit("mg/L", "mg L⁻¹")
_unit("km²", "square kilometers", "km^2")
_unit("m²", "square meters", "m^2", dimension="km²", scale="0.000001")
_unit("ha", "hectares", "hectare", dimension="km²", scale="0.01")

for symbol, label, scale in (
    ("km", "kilometer", 1000),
    ("m", "meter", 1),
    ("cm", "centimeter", "0.01"),
    ("mm", "millimeter", "0.001"),
    ("μm", "micrometer", "0.000001"),
    ("nm", "nanometer", "0.000000001"),
):
    _unit(symbol, label, label + "s", label[:-2] + "re", label[:-2] + "res", dimension="m", scale=scale)

for symbol, label, scale in (
    ("kg", "kilogram", 1000),
    ("g", "gram", 1),
    ("mg", "milligram", "0.001"),
    ("μg", "microgram", "0.000001"),
    ("ng", "nanogram", "0.000000001"),
):
    _unit(symbol, label, label + "s", dimension="g", scale=scale)

for prefix, scale in (("", 1), ("k", 1000), ("M", 10**6), ("G", 10**9)):
    for symbol in ("Pa", "Hz", "eV"):
        _unit(prefix + symbol, dimension=symbol, scale=scale)

for symbol in [
    "M",
    "mM",
    "μM",
    "nM",
    "pM",
    "MB",
    "Mb",
    "GB",
    "Gb",
    "W",
    "μW",
    "V",
    "mV",
    "J",
    "PJ",
    "Wh",
    "Hz/s",
    "kcal/mol",
    "kJ/mol",
    "mmHg",
    "dB",
    "ng/mL",
    "μg/mL",
    "pg/mL",
    "μmol/L",
    "μg/g",
    "g/kg",
    "cm/s",
    "m/s",
    "kg/m³",
    "g/dl",
    "kg/km²",
    "fps",
    "d⁻¹",
    "Å",
    "Å²",
    "L",
    "mL",
    "μL",
    "L/min",
    "kPa/L/s",
    "meV/Å",
]:
    _unit(symbol)

_SCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9}
for label, scale in _SCALES.items():
    _unit(label, label + "s", dimension="number", scale=scale)
    for currency in ("USD", "EUR", "GBP", "CNY"):
        _unit(f"{label} {currency}", dimension=currency, scale=scale)


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip())


def _spaces(text: str) -> str:
    return " ".join(_normalize(text).split())


def _unit_name(s: str) -> str | None:
    s = _spaces(s).replace("µ", "μ")
    if not s or s in {"number", "count"} or "_" in s:
        return None
    if s in _NAMES:
        return _NAMES[s]
    if s.isascii() and len(s) > 3 and s.lower() in _NAMES and s.isalpha():
        return _NAMES[s.lower()]
    first, _, last = s.partition(" ")
    if first in _SCALES and _NAMES.get(last) in {"USD", "EUR", "GBP", "CNY"}:
        return first + " " + _NAMES[last]
    return None


# Match the mantissa before interpreting a suffix, so a malformed or unknown
# suffix cannot disappear. All lengths/exponents are bounded before Fraction.
_MANTISSA = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
_PLAIN = re.compile(rf"({_MANTISSA})(?:[eE]([+-]?[0-9]+))?")
_POWER = re.compile(r"(?:\^([+-]?[0-9]+)|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))")
_SUPER = str.maketrans("⁻⁺⁰¹²³⁴⁵⁶⁷⁸⁹", "-+0123456789")
_CURRENCY = re.compile(r"^(US ?\$|\$|£|€|USD|GBP|CNY|EUR)\s*")


def _number(raw: str) -> tuple[str, str | None]:
    """Return an exact decimal spelling and the explicit unit, if any."""
    if len(raw) > 256:
        raise ValueError("number_length")
    text = _spaces(raw).replace("−", "-")
    prefix = _CURRENCY.match(text)
    if prefix:
        text = text[prefix.end() :]
    m = _PLAIN.match(text)
    if not m:
        raise ValueError("number_syntax")
    mantissa, exponent = m.groups()
    tail = text[m.end() :].strip()
    if not exponent:
        power = re.match(r"(?:×|x|\*)\s*10", tail)
        if power or mantissa in ("10", "-10", "+10"):
            exp = _POWER.match(tail, power.end() if power else 0)
            if exp:
                exponent = exp[1] or exp[2].translate(_SUPER)
                tail = tail[exp.end() :].strip()
                if not power:
                    mantissa = "-1" if mantissa.startswith("-") else "1"
    mantissa = mantissa.replace(",", "")
    if sum(ch.isdigit() for ch in mantissa) > 100 or abs(int(exponent or "0")) > 300:
        raise ValueError("number_bounds")
    if prefix:
        if tail and tail not in _SCALES:
            raise ValueError("unit_conflict")
        tail = (tail + " " + prefix[1]).strip()
    unit = _unit_name(tail)
    if tail and unit is None:
        raise ValueError("unsupported_unit")
    return mantissa + ("e" + exponent if exponent else ""), unit


def _fraction(num: str) -> Fraction:
    return Fraction(Decimal(num))


def _quantity_match(ref, prediction):
    if ref.get("allow_fraction") and (
        parts := re.fullmatch(r"([+-]?[0-9]{1,100})\s*/\s*([0-9]{1,100})", prediction)
    ):
        denominator = int(parts[2])
        return denominator != 0 and Fraction(int(parts[1]), denominator) == _fraction(ref["value"])
    try:
        number, explicit = _number(prediction)
    except ValueError:
        return False
    if explicit is None and not ref["allow_bare"]:
        return False
    unit = ref["unit"]
    source = explicit or unit
    dim, mul = _UNITS[source]
    ref_dim, ref_mul = _UNITS[unit]
    if dim != ref_dim:
        return False
    if ref.get("fixed_places", False) and (
        "e" in number or source != unit or len(number.partition(".")[2]) != ref["places"]
    ):
        return False
    return _fraction(number) * mul == _fraction(ref["value"]) * ref_mul


# Restrict the unit to a requested quantity, never infer it just because
# another value elsewhere in the question has a unit.
_PP = re.compile(
    r"\b(?:how many|in|of|what|by)\s+percentage[- ]points?\b|\bpercentage[- ]point (?:difference|increase|decrease|gap|change)\b",
    re.IGNORECASE,
)
_PERCENT = re.compile(
    r"\b(?:what|which|as a|in|by what|how much in)\s+(?:relative |total |combined |average |mean )?percent(?:age)?s?\b(?![- ]points?)|\bin %",
    re.IGNORECASE,
)
_UNIT_PREFIX = re.compile(
    r"\b(?:how many|in(?: units of)?|expressed as)\s+(?=([^,;:?!]{1,40}))", re.IGNORECASE
)
_COUNT = re.compile(r"\b(?:how many(?! times)|(?:total )?number of|count of)\b", re.IGNORECASE)
_PLACES = re.compile(
    r"\b(?:round(?:ed)?(?: (?:the |your )?(?:result|answer|value))? (?:to|at) |"
    r"(?:use|give|report|show|display|format)(?: (?:the |your )?(?:result|answer|value))? (?:with |to )?|"
    r"(?:to|with) exactly )(?P<fixed>exactly )?(?P<n>[0-9]+|one|two|three|four|five|six)"
    r" decimal places?\b",
    re.IGNORECASE,
)


def _target_unit(question: str) -> str | None:
    if _PP.search(question):
        return "percentage_point"
    if _PERCENT.search(question):
        return "percent"
    units = set()
    for m in _UNIT_PREFIX.finditer(question):
        after = m[1].strip()
        words = after.split()
        for end in range(min(6, len(words)), 0, -1):
            unit = _unit_name(" ".join(words[:end]))
            if unit:
                if end < len(words) and (words[end] in {"per", "/", "·"} or re.search(r"[⁻^]", words[end])):
                    raise ValueError("unsupported_compound_unit")
                units.add(unit)
                break
        else:
            if re.fullmatch(r"(?!R\^)[a-zA-Zμµ°Å]{1,5}(?:/|\^|⁻|·)\S+", after):
                raise ValueError("unsupported_compound_unit")
    if len(units) > 1:
        raise ValueError("ambiguous_target_unit")
    return next(iter(units), None)


def _quantity(display: str, question: str) -> dict:
    value, stated = _number(display)
    target = _target_unit(question)
    if stated and target and stated != target:
        raise ValueError("unit_conflict")
    unit = stated or target or "number"
    if unit == "number" and _COUNT.search(question) and _fraction(value).denominator == 1:
        unit = "count"
    item = {
        "type": "quantity",
        "value": value,
        "unit": unit,
        "allow_bare": not stated or target == stated,
        "precision": "exact",
    }
    if re.search(r"\bsignificant (?:figures|digits)\b", question, re.IGNORECASE):
        raise ValueError("unsupported_precision")
    matches = list(_PLACES.finditer(question))
    if len(matches) > 1:
        raise ValueError("ambiguous_precision")
    if matches:
        m = matches[0]
        n = m["n"].lower()
        digits = int(n) if n.isdecimal() else ["zero", "one", "two", "three", "four", "five", "six"].index(n)
        item.update(
            precision="decimal_places",
            places=digits,
            rounding="ROUND_HALF_UP",
            fixed_places="exactly" in m[0].lower(),
        )
        _check_precision(item)
    elif unit == "number" and re.search(
        r"\b(?:what fraction|as a fraction|fraction or decimal)\b", question, re.IGNORECASE
    ):
        item["allow_fraction"] = True
    return item


def _check_precision(item):
    places = item.get("places")
    if type(places) is not int or not 0 <= places <= 100 or item.get("rounding") != "ROUND_HALF_UP":
        raise ValueError("invalid_precision")
    if type(item.get("fixed_places", False)) is not bool:
        raise ValueError("invalid_precision")
    # A reference already represents the checked, rounded answer. Do not
    # silently round an inconsistent GT or an overprecise prediction.
    if (_fraction(item["value"]) * 10**places).denominator != 1:
        raise ValueError("unrounded_reference")


_MONTHS = {}
for _i, _month in enumerate(
    (
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ),
    1,
):
    _MONTHS[_month[:3]] = _MONTHS[_month] = _i


def _date(text: str) -> tuple[str, str] | None:
    """Only ISO or unambiguous English month names. Never guess MM/DD vs DD/MM."""
    s = _spaces(text).lower()
    if m := re.fullmatch(r"([0-9]{4})(?:-([0-9]{2})(?:-([0-9]{2}))?)?", s):
        year, month, day = m.groups()
    elif m := re.fullmatch(r"([a-z]+)\.? (?:([0-9]{1,2}),? )?([0-9]{4})", s):
        month, day, year = m.groups()
        if month not in _MONTHS:
            return None
        month = _MONTHS[month]
    elif m := re.fullmatch(r"([0-9]{1,2}) ([a-z]+)\.? ([0-9]{4})", s):
        day, month, year = m.groups()
        if month not in _MONTHS:
            return None
        month = _MONTHS[month]
    else:
        return None
    try:
        parsed = date(int(year), int(month or 1), int(day or 1)).isoformat()
    except ValueError:
        raise ValueError("invalid_calendar_date") from None
    if not month:
        return parsed[:4], "year"
    return (parsed, "day") if day else (parsed[:7], "month")


# Implicit endpoints are kept distinct from mathematical open/closed intervals.
_INTERVAL = re.compile(r"([\[(])\s*([^,\]]+)\s*,\s*([^)\]]+)\s*([\])])\s*(.*)")
_SPAN = re.compile(r"([+-]?[0-9]+(?:\.[0-9]+)?)\s*(?:–|—|-| to )\s*([+-]?[0-9]+(?:\.[0-9]+)?)\s*(.*)")


def _range(text: str) -> dict:
    if len(text) > 256:
        raise ValueError("range_length")
    s = _spaces(text).replace("−", "-")
    if m := _INTERVAL.fullmatch(s):
        left, lo, hi, right, suffix = m.groups()
        closure = left + right
    elif m := _SPAN.fullmatch(s):
        lo, hi, suffix = m.groups()
        closure = "unspecified"
    else:
        raise ValueError("unsupported_range")
    lo, a = _number(lo)
    hi, b = _number(hi)
    unit = _unit_name(suffix)
    if (suffix and not unit) or a != b or (unit and a) or _fraction(lo) > _fraction(hi):
        raise ValueError("ambiguous_range")
    return {"lo": lo, "hi": hi, "closure": closure, "unit": unit or a or "number"}


_IDENT_Q = re.compile(
    r"\b(?:version(?: number)?|accession(?: number)?|identifier|ISBN|ISSN|DOI|"
    r"(?:trial|project|grant|reference|citation|equation|experiment|figure|table|section|page|model)"
    r" numbers?|(?:which|what) (?:section|figure|table|page|reference|citation|gene|code|model ID))\b",
    re.IGNORECASE,
)
_YEAR_Q = re.compile(
    r"\b(?:(?:which|what) (?:publication |calendar )?year|year (?:of publication|was)|(?:published|received|accepted) in which year)\b",
    re.IGNORECASE,
)
_DATE_Q = re.compile(
    r"\b(?:(?:what|which) (?:is |are |was |were )?(?:the )?(?:(?:publication|published|received|accepted|submission|start|end) )?dates?|on what date)\b",
    re.IGNORECASE,
)
_RANGE_Q = re.compile(r"\b(?:range|interval|limits?|age group|period)\b", re.IGNORECASE)
_ID_TOKEN = re.compile(
    r"(?:\[[0-9]+\]|[A-Za-z0-9]+(?:_[A-Za-z0-9]+)+|"
    r"[vV]?[0-9]+(?:\.[0-9]+){2,}|https?://\S+|10\.[0-9]{4,}/\S+)"
)
_LITERAL = re.compile(r"(?:[A-Za-zα-ωΑ-Ω](?:\([A-Za-z0-9_]+\))?|[^\s=]+\s*[=<>≤≥]\s*\S+)")
_BOOLEAN_Q = re.compile(
    r"\b(?:is|are|was|were|does|do|did|can|has|have|should|could|would|whether|true or false)\b",
    re.IGNORECASE,
)


def _infer(display, question, numeric):
    s = _spaces(display)
    if re.fullmatch(r"(?i:[+-]?(?:nan|inf(?:inity)?))", s):
        raise ValueError("nonfinite_number")
    if s.lower() in {"yes", "no", "true", "false"} and _BOOLEAN_Q.search(question):
        return {"type": "boolean", "value": s.lower() in ("yes", "true")}
    if (not numeric and _ID_TOKEN.fullmatch(s)) or (
        _IDENT_Q.search(question) and not _COUNT.search(question) and re.fullmatch(r"[A-Za-z0-9_.\-/]+", s)
    ):
        return {"type": "identifier"}
    if _YEAR_Q.search(question) and re.fullmatch(r"[0-9]{4}", s):
        result = _date(s)
        return {"type": "date", "value": result[0], "granularity": result[1]}
    if not numeric and _RANGE_Q.search(question) and (_SPAN.fullmatch(s) or _INTERVAL.fullmatch(s)):
        return dict(type="range", **_range(s))
    if not numeric and not re.fullmatch(r"[0-9]{4}", s):
        result = _date(s)
        if result:
            return {"type": "date", "value": result[0], "granularity": result[1]}
        if _DATE_Q.search(question) or re.fullmatch(r"[0-9]{1,4}/[0-9]{1,2}/[0-9]{1,4}", s):
            raise ValueError("ambiguous_date")
    if re.fullmatch(r"0[0-9]+", s):
        return {"type": "identifier"}
    if numeric:
        return _quantity(s, question)
    if _LITERAL.fullmatch(s):
        return {"type": "literal"}
    if re.match(r"^(?:[+−-]?(?:[0-9]|\.[0-9])|[$£€]|(?:US ?\$|USD|EUR|GBP|CNY)\s*[0-9])", s):
        return _quantity(s, question)
    if re.fullmatch(r"[A-Za-zα-ωΑ-Ω][\w.-]*[0-9][\w.-]*", s):
        return {"type": "identifier"}
    if re.search(r"(?:[±≤≥=<>]|\\(?:frac|sum|begin|text)|\^\{|\d\s*%|[*/]\s*\d)", s):
        raise ValueError("complex_expression")
    return {"type": "text"}


def infer_atom(display: str, question: str, *, numeric: bool = False, role: str | None = None) -> dict:
    """Build one atomic reference. ValueError denotes a review reason."""
    if not isinstance(display, str) or not display.strip():
        raise ValueError("invalid_display")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("invalid_question")
    if role is not None and (not isinstance(role, str) or not role.strip()):
        raise ValueError("invalid_role")
    return dict(display=display, role=role, aliases=[], **_infer(display, _spaces(question), numeric))


def match_atom(item: dict, prediction: str) -> bool | None:
    """Compare against a validated item. No partial parsing or Judge fallback for typed values."""
    if not isinstance(prediction, str) or not prediction.strip():
        return False
    kind = item["type"]
    text = _normalize(prediction)
    if kind == "quantity":
        return _quantity_match(item, text)
    if kind == "date":
        try:
            return _date(text) == (item["value"], item["granularity"])
        except ValueError:
            return False
    if kind == "range":
        try:
            values = _range(text)
        except ValueError:
            return False
        return (
            values["closure"] == item["closure"]
            and values["unit"] == item["unit"]
            and all(_fraction(values[key]) == _fraction(item[key]) for key in ("lo", "hi"))
        )
    if kind == "boolean":
        options = ("yes", "true") if item["value"] else ("no", "false")
        return text.lower() in options
    if kind not in ("identifier", "literal", "text"):
        raise ValueError("unsupported_atom")
    norm = _spaces if kind == "text" else _normalize
    if any(norm(text) == norm(value) for value in (item["display"], *item["aliases"])):
        return True
    return None if kind == "text" else False


def validate_atom(item: dict) -> None:
    """Reject malformed or internally inconsistent references before comparing any predictions."""
    if not isinstance(item, dict) or not {"type", "display", "role", "aliases"} <= item.keys():
        raise ValueError("invalid_atom")
    display, aliases, role = item["display"], item["aliases"], item["role"]
    if not isinstance(display, str) or not display.strip():
        raise ValueError("invalid_display")
    if role is not None and (not isinstance(role, str) or not role.strip()):
        raise ValueError("invalid_role")
    if not isinstance(aliases, list) or not all(isinstance(a, str) and a.strip() for a in aliases):
        raise ValueError("invalid_alias")
    kind = item["type"]
    if kind == "quantity":
        value, unit = item.get("value"), item.get("unit")
        if not isinstance(value, str) or len(value) > 256 or not _PLAIN.fullmatch(value) or "," in value:
            raise ValueError("invalid_value")
        _number(value)
        if not isinstance(unit, str) or unit not in _UNITS or type(item.get("allow_bare")) is not bool:
            raise ValueError("invalid_unit")
        if unit == "count" and _fraction(value).denominator != 1:
            raise ValueError("invalid_count")
        if type(item.get("allow_fraction", False)) is not bool or (
            item.get("allow_fraction")
            and (unit != "number" or not item["allow_bare"] or item.get("precision") != "exact")
        ):
            raise ValueError("invalid_fraction_policy")
        if item.get("precision") == "decimal_places":
            _check_precision(item)
        elif item.get("precision") != "exact" or any(
            k in item for k in ("fixed_places", "rounding", "places")
        ):
            raise ValueError("invalid_precision")
    elif kind == "boolean":
        if type(item.get("value")) is not bool:
            raise ValueError("invalid_boolean")
    elif kind == "date":
        if not isinstance(item.get("value"), str) or item.get("granularity") not in ("year", "month", "day"):
            raise ValueError("invalid_date")
    elif kind == "range":
        if not all(item.get(k) == v for k, v in _range(display).items()):
            raise ValueError("invalid_range")
    elif kind not in ("identifier", "literal", "text"):
        raise ValueError("unsupported_atom")
    for sample in (display, *aliases):
        if match_atom(item, sample) is not True:
            raise ValueError("inconsistent_reference")
