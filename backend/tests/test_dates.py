import pandas as pd
import pytest

from app.data_engine.semantic import detect_date_format


def test_iso_dates():
    r = detect_date_format(pd.Series(["2026-11-18", "2026-01-05"]))
    assert r["format"] == "%Y-%m-%d"
    assert r["ambiguous"] is False


def test_day_first_resolved_by_value_over_12():
    r = detect_date_format(pd.Series(["18/11/2026", "05/01/2026"]))
    assert r["format"] == "%d/%m/%Y"
    assert r["ambiguous"] is False


def test_ambiguous_day_month():
    r = detect_date_format(pd.Series(["03/04/2026", "05/06/2026"]))
    assert r["ambiguous"] is True
    assert r["format"] == "%d/%m/%Y"
    assert "%m/%d/%Y" in r["candidates"]


def test_non_dates_return_none():
    assert detect_date_format(pd.Series(["Asha", "Ravi"])) is None
    assert detect_date_format(pd.Series(["25", "30"])) is None


def test_month_name_format():
    r = detect_date_format(pd.Series(["18 Nov 2026", "05 Jan 2026"]))
    assert r["format"] == "%d %b %Y"


def test_may_is_not_ambiguous():
    r = detect_date_format(pd.Series(["18 May 2026", "05 May 2026"]))
    assert r["ambiguous"] is False


def test_few_bad_values_tolerated():
    s = pd.Series(["2026-11-18", "2026-11-19", "2026-11-20", "2026-11-21", "bad"])
    r = detect_date_format(s)
    assert r["format"] == "%Y-%m-%d"
    assert r["ratio"] == pytest.approx(0.8)


def test_missing_ignored():
    r = detect_date_format(pd.Series(["2026-11-18", None]))
    assert r["ratio"] == 1.0