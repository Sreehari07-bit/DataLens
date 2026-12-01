import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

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
MIN_ROWS_ML = 20


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]


def _explain_row(row: pd.Series, medians: pd.Series, scales: pd.Series) -> str:
    best_col, best_z = None, 0.0
    for col in row.index:
        if scales[col] == 0:
            continue
        z = abs(row[col] - medians[col]) / scales[col]
        if z > best_z:
            best_col, best_z = col, z
    if best_col is None:
        return "unusual overall pattern"
    if best_z >= 3:
        return (f"most extreme in '{best_col}': {row[best_col]:g} "
                f"vs typical {medians[best_col]:g}")
    return ("unusual combination of values (no single column is extreme; "
            f"closest is '{best_col}')")


def isolation_forest_outliers(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    contamination: float = 0.01,
    random_state: int = 42,
) -> list[dict]:
    cols = columns if columns is not None else _numeric_columns(df)
    if not cols:
        return []
    data = df[cols].dropna()
    if len(data) < MIN_ROWS_ML:
        return []
    model = IsolationForest(
        n_estimators=200, contamination=contamination, random_state=random_state
    )
    labels = model.fit_predict(data)
    scores = -model.score_samples(data)
    medians = data.median()
    scales = (data.quantile(0.75) - data.quantile(0.25)) / 1.349
    flagged = []
    for position, (idx, row) in enumerate(data.iterrows()):
        if labels[position] == -1:
            flagged.append({
                "row": int(idx),
                "values": {c: float(row[c]) for c in cols},
                "score": round(float(scores[position]), 3),
                "method": "isolation_forest",
                "reason": _explain_row(row, medians, scales),
            })
    flagged.sort(key=lambda f: f["score"], reverse=True)
    return flagged
def lof_outliers(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    n_neighbors: int = 20,
    contamination: float = 0.01,
) -> list[dict]:
    cols = columns if columns is not None else _numeric_columns(df)
    if not cols:
        return []
    data = df[cols].dropna()
    if len(data) < MIN_ROWS_ML:
        return []
    k = min(n_neighbors, len(data) - 1)
    scaled = RobustScaler().fit_transform(data)
    model = LocalOutlierFactor(n_neighbors=k, contamination=contamination)
    labels = model.fit_predict(scaled)
    scores = -model.negative_outlier_factor_
    medians = data.median()
    scales = (data.quantile(0.75) - data.quantile(0.25)) / 1.349
    flagged = []
    for position, (idx, row) in enumerate(data.iterrows()):
        if labels[position] == -1:
            flagged.append({
                "row": int(idx),
                "values": {c: float(row[c]) for c in cols},
                "score": round(float(scores[position]), 3),
                "method": "lof",
                "reason": (f"{scores[position]:.2f}x less dense than its {k} nearest neighbours; "
                           + _explain_row(row, medians, scales)),
            })
    flagged.sort(key=lambda f: f["score"], reverse=True)
    return flagged