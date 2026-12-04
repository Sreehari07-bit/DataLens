import pandas as pd
from rapidfuzz import fuzz


def exact_duplicates(df, columns=None):
    cols = list(df.columns) if columns is None else list(columns)
    if not cols:
        return []
    complete = df[cols].dropna()
    repeated = complete[complete.duplicated(keep=False)]
    groups = []
    for _, group in repeated.groupby(cols, sort=False):
        groups.append({
            "rows": group.index.tolist(),
            "values": [v.item() if hasattr(v, "item") else v for v in group.iloc[0]],
        })
    return groups


def near_duplicates(series, threshold=90):
    original = series.dropna().astype(str)
    items = [(idx, text, text.strip().lower()) for idx, text in original.items()]

    blocks = {}
    for item in items:
        first_char = item[2][:1]
        blocks.setdefault(first_char, []).append(item)

    pairs = []
    for block in blocks.values():
        for a in range(len(block)):
            for b in range(a + 1, len(block)):
                idx_a, text_a, clean_a = block[a]
                idx_b, text_b, clean_b = block[b]
                if clean_a == clean_b:
                    continue
                score = fuzz.ratio(clean_a, clean_b)
                if score >= threshold:
                    pairs.append({
                        "rows": [idx_a, idx_b],
                        "values": [text_a, text_b],
                        "score": round(score, 1),
                    })
    return pairs