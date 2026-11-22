import pandas as pd
import pytest

from app.data_engine.semantic import numeric_hint, uniqueness_ratio


def test_uniqueness_ratio():
    assert uniqueness_ratio(pd.Series([1, 1, 2, 3])) == pytest.approx(0.75)
    assert uniqueness_ratio(pd.Series([None, None])) == 0.0


def test_consecutive_ids():
    h = numeric_hint(pd.Series(range(1, 11)))
    assert h["semantic_type"] == "identifier"
    assert h["confidence"] == 0.7


def test_ids_with_gaps_get_lower_confidence():
    h = numeric_hint(pd.Series([101, 205, 309, 412, 518, 623]))
    assert h["semantic_type"] == "identifier"
    assert h["confidence"] == 0.5


def test_age_like_column():
    h = numeric_hint(pd.Series([22, 25, 31, 25, 40, 22, 35, 58]))
    assert h["semantic_type"] == "age"


def test_fraction_column():
    h = numeric_hint(pd.Series([0.1, 0.25, 0.5, 0.75, 0.9, 0.33]))
    assert h["semantic_type"] == "percentage"


def test_too_few_values_gives_no_hint():
    assert numeric_hint(pd.Series([1, 2, 3])) is None


def test_text_and_boolean_columns_ignored():
    assert numeric_hint(pd.Series(["a", "b", "c", "d", "e", "f"])) is None
    assert numeric_hint(pd.Series([True, False, True, False, True])) is None


def test_salary_like_column_gets_no_hint():
    assert numeric_hint(pd.Series([50000, 52000, 50000, 61000, 52000, 75000])) is None


def test_missing_values_are_ignored():
    h = numeric_hint(pd.Series([22, 25, None, 31, 25, 40, 22]))
    assert h["semantic_type"] == "age"