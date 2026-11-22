import pandas as pd
import pytest

from app.data_engine.semantic import PATTERNS, match_ratio


def test_email_ratio_ignores_missing():
    s = pd.Series(["a@x.com", "b@y.in", "oops", None])
    assert match_ratio(s, PATTERNS["email"]) == pytest.approx(2 / 3)


def test_phone_pattern():
    s = pd.Series(["+91 98765 43210", "9876543210", "12"])
    assert match_ratio(s, PATTERNS["phone"]) == pytest.approx(2 / 3)


def test_url_pattern():
    s = pd.Series(["https://a.com/x", "http://b.in", "not a url"])
    assert match_ratio(s, PATTERNS["url"]) == pytest.approx(2 / 3)


def test_empty_series_is_zero():
    assert match_ratio(pd.Series([None, None]), PATTERNS["email"]) == 0.0