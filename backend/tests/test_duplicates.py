import pandas as pd

from app.data_engine.duplicates import exact_duplicates, near_duplicates


def test_exact_duplicates_found():
    df = pd.DataFrame({"a": [1, 2, 1, 3], "b": ["x", "y", "x", "z"]})
    assert exact_duplicates(df) == [{"rows": [0, 2], "values": [1, "x"]}]


def test_exact_duplicates_can_use_chosen_columns():
    df = pd.DataFrame({"id": [1, 2, 3], "email": ["a@x.com", "a@x.com", "b@x.com"]})
    found = exact_duplicates(df, columns=["email"])
    assert found[0]["rows"] == [0, 1]
    assert exact_duplicates(df) == []


def test_exact_duplicates_skip_missing_values():
    df = pd.DataFrame({"a": [None, None, 1]})
    assert exact_duplicates(df) == []


def test_values_are_plain_python_types():
    df = pd.DataFrame({"a": [1, 1]})
    value = exact_duplicates(df)[0]["values"][0]
    assert type(value) is int


def test_near_duplicates_finds_typo():
    s = pd.Series(["Ravi Kumar", "ravi kumr", "Anu Nair"])
    found = near_duplicates(s)
    assert len(found) == 1
    assert found[0]["rows"] == [0, 1]


def test_near_duplicates_ignores_exact_matches_and_missing():
    s = pd.Series(["Delhi", "delhi ", None])
    assert near_duplicates(s) == []


def test_data_is_never_modified():
    df = pd.DataFrame({"a": ["x", "x", None]})
    before = df.copy()
    exact_duplicates(df)
    near_duplicates(df["a"])
    assert df.equals(before)