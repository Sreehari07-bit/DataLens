import pytest

from app.data_engine import loader


def test_sanitize_removes_path():
    assert loader.sanitize_filename("../../my file.csv") == "my_file.csv"


def test_sanitize_rejects_empty():
    with pytest.raises(loader.DatasetLoadError):
        loader.sanitize_filename("...")


def test_bad_extension_rejected():
    with pytest.raises(loader.DatasetLoadError):
        loader.validate_extension("evil.exe", (".csv", ".xlsx"))


def test_fake_xlsx_rejected():
    with pytest.raises(loader.DatasetLoadError):
        loader.validate_content(b"not a zip", ".xlsx", 100)


def test_load_csv():
    df = loader.load_dataframe(b"name,age\nAsha,30\nRavi,25\n", ".csv")
    assert df.shape == (2, 2)


def test_header_only_csv_rejected():
    with pytest.raises(loader.DatasetLoadError):
        loader.load_dataframe(b"a,b,c\n", ".csv")