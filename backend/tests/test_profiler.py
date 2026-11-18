import pandas as pd
import pytest

from app.data_engine import profiler


def test_duplicates_and_missing():
    df = pd.DataFrame({"a": [1, 1, 3], "b": ["x", "x", None]})
    p = profiler.profile_dataframe(df)
    assert p["exact_duplicate_rows"] == 1
    assert p["total_missing_cells"] == 1
    assert p["missing_cells_pct"] == 16.67


def test_outlier_flagged():
    s = pd.Series([20, 21, 22, 23, 24, 25, 26, 27, 28, 500])
    assert profiler.iqr_outlier_count(s) == 1


def test_no_outlier_in_constant_column():
    assert profiler.iqr_outlier_count(pd.Series([5, 5, 5, 5, 5])) == 0


def test_correlation_needs_two_numeric_columns():
    assert profiler.correlation_matrix(pd.DataFrame({"a": [1, 2, 3]})) is None


def test_perfect_correlation():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [2, 4, 6]})
    corr = profiler.correlation_matrix(df)
    assert corr["values"][0][1] == pytest.approx(1.0)