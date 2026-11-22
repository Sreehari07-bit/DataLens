import pandas as pd
import pytest

from app.data_engine.semantic import infer_column, infer_dataframe


def test_email_values_win():
    r = infer_column(pd.Series(["a@x.com", "b@y.in", "c@z.org"], name="contact"))
    assert r["semantic_type"] == "email"
    assert r["confidence"] >= 0.9
    assert r["needs_review"] is False


def test_phone_numbers_are_not_mistaken_for_ids():
    s = pd.Series([9876543210, 9123456780, 9988776655, 9012345678, 9345678901], name="phone")
    r = infer_column(s)
    assert r["semantic_type"] == "phone"
    assert any(a["semantic_type"] == "identifier" for a in r["alternatives"])


def test_name_and_values_agree_on_age():
    r = infer_column(pd.Series([22, 25, 31, 25, 40, 22, 35, 58], name="age"))
    assert r["semantic_type"] == "age"
    assert r["confidence"] == pytest.approx(0.74)
    assert r["needs_review"] is False


def test_age_named_text_column_is_not_age():
    r = infer_column(pd.Series(["old", "young", "old", "mid", "young"], name="age"))
    assert r["semantic_type"] != "age"


def test_name_beats_weak_value_pattern():
    r = infer_column(pd.Series([30, 45, 45, 60, 30, 75, 90], name="salary"))
    assert r["semantic_type"] == "money"
    assert any(a["semantic_type"] == "age" for a in r["alternatives"])


def test_sequential_ids():
    r = infer_column(pd.Series(range(1, 11), name="customer_id"))
    assert r["semantic_type"] == "identifier"
    assert r["confidence"] == pytest.approx(0.88)


def test_unknown_column_needs_review():
    r = infer_column(pd.Series(["abc", "xyz", "qrs"], name="x1"))
    assert r["semantic_type"] == "unknown"
    assert r["confidence"] == 0.0
    assert r["needs_review"] is True


def test_name_only_hint_needs_review():
    r = infer_column(pd.Series(["Bengaluru", "Mysuru", "Hubli"], name="city"))
    assert r["semantic_type"] == "geographic"
    assert r["needs_review"] is True


def test_ambiguous_date_needs_review():
    r = infer_column(pd.Series(["03/04/2026", "05/06/2026"], name="joined"))
    assert r["semantic_type"] == "date"
    assert r["needs_review"] is True
    assert any("ambiguous" in reason for reason in r["reasons"])


def test_clear_date_with_matching_name():
    r = infer_column(pd.Series(["2026-11-18", "2026-01-05"], name="joining_date"))
    assert r["semantic_type"] == "date"
    assert r["needs_review"] is False


def test_constraints_and_reasons_present():
    r = infer_column(pd.Series(range(1, 11), name="id"))
    assert "must be unique" in r["suggested_constraints"]
    assert len(r["reasons"]) >= 1


def test_infer_dataframe_one_result_per_column():
    df = pd.DataFrame({"email": ["a@x.com", "b@y.in"], "age": [20, 30]})
    results = infer_dataframe(df)
    assert [r["column"] for r in results] == ["email", "age"]