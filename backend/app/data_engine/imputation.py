import pandas as pd

LEAVE_ALONE = {"identifier", "email", "phone", "url", "date", "person_name"}


def suggest_imputation(series, semantic_type=None):
    missing = int(series.isna().sum())
    if missing == 0:
        return {"strategy": "none", "missing": 0, "reason": "no missing values"}
    if series.notna().sum() == 0:
        return {"strategy": "leave", "missing": missing, "reason": "column is entirely empty"}
    if semantic_type in LEAVE_ALONE:
        return {
            "strategy": "leave",
            "missing": missing,
            "reason": f"{semantic_type} values cannot be guessed",
        }
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        skew = float(series.skew())
        if abs(skew) > 1:
            return {
                "strategy": "median",
                "missing": missing,
                "reason": f"numeric, skew {skew:.2f}, so median resists extreme values",
            }
        return {
            "strategy": "mean",
            "missing": missing,
            "reason": f"numeric, skew {skew:.2f}, so mean",
        }
    return {
        "strategy": "mode",
        "missing": missing,
        "reason": "not numeric, so use the most common value",
    }


def apply_imputation(series, strategy):
    filled = series.copy()
    if strategy not in ("mean", "median", "mode") or series.dropna().empty:
        return filled
    if strategy == "mean":
        value = series.mean()
    elif strategy == "median":
        value = series.median()
    else:
        value = series.mode().iloc[0]
    return filled.fillna(value)