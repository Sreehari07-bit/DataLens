import numpy as np
import pandas as pd
import pytest

from app.ml_engine.anomaly import lof_outliers


def two_density_df(seed):
    rng = np.random.RandomState(seed)
    dense = rng.normal(0, 0.3, (150, 2))
    sparse = rng.uniform(7, 13, (50, 2))
    points = np.vstack([dense, sparse, [[1.5, 0.0]]])
    return pd.DataFrame(points, columns=["a", "b"])


def age_salary_df(extra_row=None):
    rng = np.random.RandomState(0)
    df = pd.DataFrame({
        "age": rng.normal(35, 5, 200),
        "salary": rng.normal(60000, 8000, 200),
    })
    if extra_row is not None:
        df.loc[200] = extra_row
    return df


@pytest.mark.parametrize("seed", range(6))
def test_finds_local_outlier_next_to_a_dense_cluster(seed):
    found = lof_outliers(two_density_df(seed))
    assert found[0]["row"] == 200
    assert found[0]["method"] == "lof"
    assert found[0]["score"] > 1


def test_reason_mentions_neighbours_and_density():
    found = lof_outliers(two_density_df(0))
    assert "less dense than its 20 nearest neighbours" in found[0]["reason"]


def test_columns_on_different_scales_are_comparable():
    found = lof_outliers(age_salary_df(extra_row=[70, 60000]))
    assert found[0]["row"] == 200
    assert "'age'" in found[0]["reason"]


def test_results_sorted_and_count_follows_contamination():
    df = age_salary_df()
    found = lof_outliers(df, contamination=0.05)
    scores = [f["score"] for f in found]
    assert scores == sorted(scores, reverse=True)
    assert 8 <= len(found) <= 12


def test_neighbour_count_is_capped_for_small_data():
    df = age_salary_df().head(25)
    assert isinstance(lof_outliers(df, n_neighbors=100), list)


def test_too_few_rows_flags_nothing():
    assert lof_outliers(age_salary_df().head(10)) == []


def test_rows_with_missing_values_are_skipped():
    df = age_salary_df()
    df.loc[5, "age"] = np.nan
    found = lof_outliers(df, contamination=0.05)
    assert all(f["row"] != 5 for f in found)


def test_text_columns_ignored_and_columns_can_be_chosen():
    df = age_salary_df(extra_row=[70, 60000])
    df["name"] = "abc"
    assert list(lof_outliers(df)[0]["values"]) == ["age", "salary"]
    chosen = lof_outliers(df, columns=["age"])
    assert all(list(f["values"]) == ["age"] for f in chosen)


def test_no_numeric_columns_flags_nothing():
    df = pd.DataFrame({"a": ["x"] * 30, "b": ["y"] * 30})
    assert lof_outliers(df) == []
    assert lof_outliers(age_salary_df(), columns=[]) == []


def test_data_is_never_modified():
    df = age_salary_df(extra_row=[70, 60000])
    before = df.copy()
    lof_outliers(df)
    assert df.equals(before)