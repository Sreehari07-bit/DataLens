import pandas as pd

MIN_VALUES = 5


def _clean_numeric(series: pd.Series) -> pd.Series | None:
    if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
        return None
    s = series.dropna()
    return s if len(s) >= MIN_VALUES else None


def zscore_outliers(series: pd.Series, threshold: float = 3.0) -> list[dict]:
    s = _clean_numeric(series)
    if s is None:
        return []
    mean, std = float(s.mean()), float(s.std())
    if std == 0:
        return []
    flagged = []
    for idx, value in s.items():
        z = (float(value) - mean) / std
        if abs(z) > threshold:
            side = "above" if z > 0 else "below"
            flagged.append({
                "row": int(idx),
                "value": float(value),
                "score": round(abs(z), 2),
                "method": "zscore",
                "reason": (f"value {value:g} is {abs(z):.1f} standard deviations {side} "
                           f"the mean (mean {mean:.2f}, std {std:.2f})"),
            })
    return flagged


def iqr_outliers(series: pd.Series, factor: float = 1.5) -> list[dict]:
    s = _clean_numeric(series)
    if s is None:
        return []
    q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
    iqr = q3 - q1
    if iqr == 0:
        return []
    lower, upper = q1 - factor * iqr, q3 + factor * iqr
    flagged = []
    for idx, value in s.items():
        v = float(value)
        if v > upper:
            score = (v - upper) / iqr
            reason = f"value {v:g} is above the upper fence {upper:g} (Q3 {q3:g} + {factor} x IQR {iqr:g})"
        elif v < lower:
            score = (lower - v) / iqr
            reason = f"value {v:g} is below the lower fence {lower:g} (Q1 {q1:g} - {factor} x IQR {iqr:g})"
        else:
            continue
        flagged.append({"row": int(idx), "value": v, "score": round(score, 2),
                        "method": "iqr", "reason": reason})
    return flagged


STATISTICAL_METHODS = {"zscore": zscore_outliers, "iqr": iqr_outliers}


def detect_statistical(df: pd.DataFrame, method: str) -> dict[str, list[dict]]:
    detector = STATISTICAL_METHODS[method]
    return {col: detector(df[col]) for col in df.columns if detector(df[col])}