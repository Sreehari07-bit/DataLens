import numpy as np
import pandas as pd

from app.ml_engine.anomaly import iqr_outliers, isolation_forest_outliers


def make_df(extra_row=None):
    rng = np.random.RandomState(0)
    x = rng.uniform(0, 20, 200)
    y = 2 * x + rng.normal(0, 0.5, 200)
    df = pd.DataFrame({"x": x, "y": y})
    if extra_row is not None:
        df.loc[200] = extra_row
    return df


def test_flags_a_combination_no_single_column_reveals():
    df = make_df(extra_row=[2.0, 38.0])
    assert iqr_outliers(df["x"]) == []
    assert iqr_outliers(df["y"]) == []
    found = isolation_forest_outliers(df)
    assert found[0]["row"] == 200
    assert found[0]["method"] == "isolation_forest"
    assert "combination" in found[0]["reason"]


def test_results_are_sorted_most_unusual_first():
    found = isolation_forest_outliers(make_df(extra_row=[2.0, 38.0]), contamination=0.05)
    scores = [f["score"] for f in found]
    assert scores == sorted(scores, reverse=True)


def test_contamination_controls_how_many_are_flagged():
    clean = make_df()
    assert 1 <= len(isolation_forest_outliers(clean, contamination=0.01)) <= 3
    assert 8 <= len(isolation_forest_outliers(clean, contamination=0.05)) <= 12


def test_extreme_single_column_is_named_in_reason():
    found = isolation_forest_outliers(make_df(extra_row=[500.0, 1000.0]))
    assert found[0]["row"] == 200
    assert "most extreme in" in found[0]["reason"]


def test_too_few_rows_flags_nothing():
    assert isolation_forest_outliers(make_df().head(10)) == []


def test_rows_with_missing_values_are_skipped():
    df = make_df()
    df.loc[5, "x"] = np.nan
    found = isolation_forest_outliers(df, contamination=0.05)
    assert all(f["row"] != 5 for f in found)


def test_same_seed_gives_same_answer():
    df = make_df(extra_row=[2.0, 38.0])
    assert isolation_forest_outliers(df) == isolation_forest_outliers(df)


def test_text_columns_are_ignored():
    df = make_df(extra_row=[2.0, 38.0])
    df["name"] = "abc"
    found = isolation_forest_outliers(df)
    assert list(found[0]["values"]) == ["x", "y"]


def test_columns_can_be_chosen():
    df = make_df(extra_row=[2.0, 38.0])
    found = isolation_forest_outliers(df, columns=["x"])
    assert all(list(f["values"]) == ["x"] for f in found)


def test_no_numeric_columns_flags_nothing():
    df = pd.DataFrame({"a": ["x"] * 30, "b": ["y"] * 30})
    assert isolation_forest_outliers(df) == []
    assert isolation_forest_outliers(make_df(), columns=[]) == []


def test_data_is_never_modified():
    df = make_df(extra_row=[2.0, 38.0])
    before = df.copy()
    isolation_forest_outliers(df)
    assert df.equals(before)