from app.data_engine import corrections, imputation

KINDS = ("impute", "correct", "drop_duplicates")


def _check_column(df, params):
    column = params.get("column")
    if column not in df.columns:
        raise ValueError(f"Column not found: {column}")
    return column


def apply_action(df, kind, params):
    out = df.copy()
    if kind == "impute":
        column = _check_column(df, params)
        strategy = params["strategy"]
        if strategy not in ("mean", "median", "mode"):
            raise ValueError(f"Unknown strategy: {strategy}")
        out[column] = imputation.apply_imputation(df[column], strategy)
    elif kind == "correct":
        column = _check_column(df, params)
        out[column] = corrections.apply_corrections(df[column], params["suggestions"])
    elif kind == "drop_duplicates":
        out = out.drop_duplicates(subset=params.get("columns") or None, keep="first")
    else:
        raise ValueError(f"Unknown action: {kind}")
    return out


def apply_history(df, actions):
    result = df
    for kind, params in actions:
        result = apply_action(result, kind, params)
    return result