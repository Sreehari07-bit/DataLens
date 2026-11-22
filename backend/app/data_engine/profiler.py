import math

import numpy as np
import pandas as pd

def _clean(value):
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if math.isnan(v) or math.isinf(v) else v
    return value


def detect_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "float"
    return "text"

def iqr_outlier_count(series: pd.Series) -> int:
    s = series.dropna()
    if len(s) < 4:
        return 0
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())


def profile_column(series: pd.Series) -> dict:
    n = len(series)
    missing = int(series.isna().sum())
    kind = detect_type(series)
    info = {
        "name": str(series.name),
        "detected_type": kind,
        "missing_count": missing,
        "missing_pct": round(100 * missing / n, 2),
        "unique_count": int(series.nunique()),
    }
    if kind in ("integer", "float"):
        d = series.describe()
        info["stats"] = {k: _clean(d[k]) for k in ("mean", "std", "min", "50%", "max")}
        info["potential_outliers_iqr"] = iqr_outlier_count(series)
    else:
        counts = series.value_counts().head(5)
        info["top_values"] = [{"value": _clean(v), "count": int(c)} for v, c in counts.items()]
    return info

def correlation_matrix(df: pd.DataFrame) -> dict | None:
    num = df.select_dtypes(include="number")
    if num.shape[1] < 2:
        return None
    corr = num.corr(method="pearson")
    return {
        "columns": list(corr.columns),
        "values": [[_clean(v) for v in row] for row in corr.to_numpy()],
    }


def profile_dataframe(df: pd.DataFrame) -> dict:
    n_rows, n_cols = df.shape
    total_missing = int(df.isna().sum().sum())
    return {
        "n_rows": n_rows,
        "n_columns": n_cols,
        "column_names": list(df.columns),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "total_missing_cells": total_missing,
        "missing_cells_pct": round(100 * total_missing / (n_rows * n_cols), 2),
        "columns": [profile_column(df[c]) for c in df.columns],
        "correlation": correlation_matrix(df),
    }
def preview_dataframe(df: pd.DataFrame, rows: int = 20) -> dict:
    head = df.head(rows)
    return {
        "columns": list(head.columns),
        "rows": [[_clean(v) for v in r] for r in head.itertuples(index=False, name=None)],
    }