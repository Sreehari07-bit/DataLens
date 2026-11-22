import re

import pandas as pd

PATTERNS = {
    "email": re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$"),
    "phone": re.compile(r"^\+?[\d\s\-()]{10,15}$"),
    "url": re.compile(r"^https?://[^\s]+$"),
}


def match_ratio(series: pd.Series, pattern: re.Pattern) -> float:
    values = series.dropna().astype(str).str.strip()
    if len(values) == 0:
        return 0.0
    return float(values.map(lambda v: bool(pattern.match(v))).mean())

DATE_FORMATS = [
    "%Y-%m-%d", "%d-%m-%Y", "%m-%d-%Y",
    "%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d",
    "%d.%m.%Y", "%d %b %Y", "%d %B %Y", "%b %d, %Y",
]
MIN_DATE_RATIO = 0.8


def detect_date_format(series: pd.Series) -> dict | None:
    values = series.dropna().astype(str).str.strip()
    if len(values) == 0:
        return None
    results = {}
    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(values, format=fmt, errors="coerce")
        results[fmt] = (parsed, float(parsed.notna().mean()))
    best_ratio = max(ratio for _, ratio in results.values())
    if best_ratio < MIN_DATE_RATIO:
        return None
    tied = [fmt for fmt, (_, ratio) in results.items() if ratio == best_ratio]
    first = results[tied[0]][0]
    ambiguous = any(not results[fmt][0].equals(first) for fmt in tied[1:])
    return {"format": tied[0], "ratio": best_ratio, "ambiguous": ambiguous, "candidates": tied}

NAME_HINTS = {
    "email": {"email", "mail"},
    "phone": {"phone", "mobile", "tel", "telephone"},
    "url": {"url", "link", "website"},
    "date": {"date", "dob", "joined", "joining", "created", "updated", "timestamp"},
    "age": {"age"},
    "money": {"salary", "price", "cost", "amount", "revenue", "income", "fee", "wage", "pay"},
    "identifier": {"id", "uid", "uuid", "identifier"},
    "geographic": {"city", "state", "country", "district", "pincode", "zip", "location"},
    "percentage": {"percent", "percentage", "pct"},
    "category": {"gender", "sex", "status", "type", "category", "grade"},
    "person_name": {"name", "firstname", "lastname", "fullname"},
}
NAME_CONFIDENCE = 0.6
NAME_CONFIDENCE_AMBIGUOUS = 0.4


def name_tokens(name: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    return [t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t]


def name_hint(name: str) -> dict | None:
    tokens = set(name_tokens(name))
    matches = [kind for kind, words in NAME_HINTS.items() if tokens & words]
    if not matches:
        return None
    best = matches[0]
    word = sorted(tokens & NAME_HINTS[best])[0]
    reason = f"column name contains '{word}'"
    if len(matches) > 1:
        reason += f" (also matches: {', '.join(matches[1:])})"
    confidence = NAME_CONFIDENCE if len(matches) == 1 else NAME_CONFIDENCE_AMBIGUOUS
    return {"semantic_type": best, "confidence": confidence, "reason": reason}

MIN_VALUES = 5


def uniqueness_ratio(series: pd.Series) -> float:
    s = series.dropna()
    if len(s) == 0:
        return 0.0
    return float(s.nunique() / len(s))


def numeric_hint(series: pd.Series) -> dict | None:
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        return None
    s = series.dropna()
    if len(s) < MIN_VALUES:
        return None
    lo, hi = float(s.min()), float(s.max())
    whole = bool((s % 1 == 0).all())

    if whole and uniqueness_ratio(s) >= 0.95:
        if hi - lo + 1 == s.nunique():
            return {
                "semantic_type": "identifier",
                "confidence": 0.7,
                "reason": "whole numbers, all different, counting up without gaps",
            }
        return {
            "semantic_type": "identifier",
            "confidence": 0.5,
            "reason": "whole numbers, all different",
        }
    if not whole and lo >= 0 and hi <= 1:
        return {
            "semantic_type": "percentage",
            "confidence": 0.4,
            "reason": "decimals between 0 and 1",
        }
    if whole and lo >= 0 and 15 <= hi <= 120:
        return {
            "semantic_type": "age",
            "confidence": 0.35,
            "reason": "whole numbers between 0 and 120",
        }
    return None
NUMERIC_ONLY = {"age", "money", "percentage"}
PATTERN_MIN_RATIO = 0.8
REVIEW_BELOW = 0.7

CONSTRAINTS = {
    "email": ["must match the email pattern", "no spaces"],
    "phone": ["10 to 15 digits (spaces, dashes and + allowed)"],
    "url": ["must start with http:// or https://"],
    "date": ["must parse as a date in the detected format"],
    "age": ["whole number", "between 0 and 120"],
    "money": ["not negative"],
    "identifier": ["must be unique", "must not be missing"],
    "geographic": ["text; check for spelling variants"],
    "percentage": ["between 0 and 1 (or 0 and 100)"],
    "category": ["limited set of allowed values"],
    "person_name": ["text; no digits"],
}


def _combine(confidences: list[float]) -> float:
    miss = 1.0
    for c in confidences:
        miss *= 1 - c
    return round(1 - miss, 2)


def infer_column(series: pd.Series, name: str | None = None) -> dict:
    name = str(series.name if name is None else name)
    is_numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    candidates: list[dict] = []

    for kind, pattern in PATTERNS.items():
        ratio = match_ratio(series, pattern)
        if ratio >= PATTERN_MIN_RATIO:
            candidates.append({
                "semantic_type": kind,
                "confidence": round(0.5 + 0.45 * ratio, 2),
                "reason": f"{ratio:.0%} of values look like a {kind}",
            })

    if pd.api.types.is_datetime64_any_dtype(series):
        candidates.append({"semantic_type": "date", "confidence": 0.95,
                           "reason": "stored as a date/time type"})
    elif not is_numeric:
        found = detect_date_format(series)
        if found:
            reason = f"{found['ratio']:.0%} of values parse as {found['format']}"
            if found["ambiguous"]:
                reason += " (day/month order is ambiguous)"
            candidates.append({
                "semantic_type": "date",
                "confidence": 0.6 if found["ambiguous"] else round(0.5 + 0.4 * found["ratio"], 2),
                "reason": reason,
                "ambiguous": found["ambiguous"],
            })

    hint = name_hint(name)
    if hint and not (hint["semantic_type"] in NUMERIC_ONLY and not is_numeric):
        candidates.append(hint)
    num = numeric_hint(series)
    if num:
        candidates.append(num)

    grouped: dict[str, list[dict]] = {}
    for c in candidates:
        grouped.setdefault(c["semantic_type"], []).append(c)
    results = [
        {
            "semantic_type": kind,
            "confidence": _combine([i["confidence"] for i in items]),
            "reasons": [i["reason"] for i in items],
            "ambiguous": any(i.get("ambiguous") for i in items),
        }
        for kind, items in grouped.items()
    ]
    results.sort(key=lambda r: r["confidence"], reverse=True)

    if not results:
        return {
            "column": name, "semantic_type": "unknown", "confidence": 0.0,
            "reasons": ["no rule matched this column"], "alternatives": [],
            "suggested_constraints": [], "needs_review": True,
        }
    best = results[0]
    return {
        "column": name,
        "semantic_type": best["semantic_type"],
        "confidence": best["confidence"],
        "reasons": best["reasons"],
        "alternatives": [
            {"semantic_type": r["semantic_type"], "confidence": r["confidence"]}
            for r in results[1:]
        ],
        "suggested_constraints": CONSTRAINTS.get(best["semantic_type"], []),
        "needs_review": best["confidence"] < REVIEW_BELOW or best["ambiguous"],
    }


def infer_dataframe(df: pd.DataFrame) -> list[dict]:
    return [infer_column(df[c]) for c in df.columns]