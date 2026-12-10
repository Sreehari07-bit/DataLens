from rapidfuzz import fuzz


def suggest_corrections(series, threshold=85):
    values = series.dropna().astype(str).str.strip()
    counts = values.value_counts()
    suggestions = []
    for value, count in counts.items():
        best_match = None
        best_score = 0.0
        for other, other_count in counts.items():
            if other == value or other_count <= count:
                continue
            score = fuzz.ratio(value.lower(), other.lower())
            if score > best_score:
                best_match = other
                best_score = score
        if best_match is not None and best_score >= threshold:
            suggestions.append({
                "value": value,
                "suggestion": best_match,
                "score": round(best_score, 1),
                "count": int(count),
            })
    return suggestions


def apply_corrections(series, suggestions):
    mapping = {s["value"]: s["suggestion"] for s in suggestions}
    return series.map(lambda v: mapping.get(str(v).strip(), v))