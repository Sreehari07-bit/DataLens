import pandas as pd

from app.data_engine import profiler
from app.ml_engine.anomaly import detect_statistical, iqr_outliers, zscore_outliers

AGES = pd.Series([20, 21, 22, 23, 24, 25, 26, 27, 28, 500])


def test_zscore_flags_extreme_value_in_larger_sample():
    s = pd.Series(list(range(20, 40)) * 3 + [500])
    found = zscore_outliers(s)
    assert [f["row"] for f in found] == [60]
    assert found[0]["method"] == "zscore"
    assert "standard deviations above the mean" in found[0]["reason"]


def test_small_sample_masking_zscore_misses_what_iqr_finds():
    assert zscore_outliers(AGES) == []
    found = iqr_outliers(AGES)
    assert [f["row"] for f in found] == [9]


def test_zscore_threshold_can_be_changed():
    assert [f["row"] for f in zscore_outliers(AGES, threshold=2.5)] == [9]


def test_iqr_explains_with_fence():
    f = iqr_outliers(AGES)[0]
    assert f["value"] == 500.0
    assert f["method"] == "iqr"
    assert "above the upper fence 33.5" in f["reason"]


def test_iqr_low_outlier():
    s = pd.Series([100, 101, 102, 103, 104, 105, 106, 107, 5])
    f = iqr_outliers(s)[0]
    assert f["row"] == 8
    assert "below the lower fence" in f["reason"]


def test_constant_column_flags_nothing():
    s = pd.Series([5] * 10)
    assert zscore_outliers(s) == []
    assert iqr_outliers(s) == []


def test_too_few_values_flags_nothing():
    s = pd.Series([1, 2, 1000])
    assert zscore_outliers(s) == []
    assert iqr_outliers(s) == []


def test_text_and_boolean_columns_ignored():
    assert iqr_outliers(pd.Series(["a", "b", "c", "d", "e", "f"])) == []
    assert iqr_outliers(pd.Series([True, False, True, False, True, True])) == []


def test_missing_values_ignored_and_row_label_kept():
    s = pd.Series([20, 21, 22, 23, 24, 25, 26, 27, 28, None, 500])
    assert [f["row"] for f in iqr_outliers(s)] == [10]


def test_iqr_agrees_with_profiler_count():
    assert len(iqr_outliers(AGES)) == profiler.iqr_outlier_count(AGES)


def test_detect_statistical_reports_only_columns_with_flags():
    df = pd.DataFrame({"age": AGES, "name": list("abcdefghij")})
    result = detect_statistical(df, "iqr")
    assert list(result) == ["age"]


def test_detectors_never_change_the_data():
    before = AGES.copy()
    zscore_outliers(AGES)
    iqr_outliers(AGES)
    assert AGES.equals(before)