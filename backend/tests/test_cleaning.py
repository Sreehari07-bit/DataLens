import pandas as pd

from app.core.config import settings
from app.data_engine.corrections import apply_corrections, suggest_corrections
from app.data_engine.imputation import apply_imputation, suggest_imputation

CSV = (
    b"name,age,city\n"
    b"Asha,30,Bengaluru\n"
    b"Ravi,,Bengaluru\n"
    b"Meena,40,Bengaluru\n"
    b"Kiran,30,Bengalur\n"
    b"Dev,40,Bengaluru\n"
    b"Zoya,50,Bengaluru\n"
)


def upload(client, content=CSV, name="data.csv"):
    return client.post("/api/datasets/upload", files={"file": (name, content, "text/csv")})


def test_mean_for_even_spread():
    s = pd.Series([10, 12, None, 11, 13])
    assert suggest_imputation(s, "age")["strategy"] == "mean"
    assert apply_imputation(s, "mean").tolist() == [10.0, 12.0, 11.5, 11.0, 13.0]


def test_median_for_skewed_numbers():
    s = pd.Series([30, 32, 35, 5000, None, 31, 33])
    assert suggest_imputation(s, "money")["strategy"] == "median"
    assert apply_imputation(s, "median").iloc[4] == 32.5


def test_mode_for_text():
    s = pd.Series(["a", "a", "b", None])
    assert suggest_imputation(s, "category")["strategy"] == "mode"
    assert apply_imputation(s, "mode").iloc[3] == "a"


def test_unguessable_types_are_left_alone():
    s = pd.Series(["a@x.com", None])
    assert suggest_imputation(s, "email")["strategy"] == "leave"


def test_nothing_to_fill():
    assert suggest_imputation(pd.Series([1, 2, 3]), "age")["strategy"] == "none"


def test_apply_imputation_does_not_change_original():
    s = pd.Series([10, 12, None, 11, 13])
    before = s.copy()
    apply_imputation(s, "mean")
    assert s.equals(before)


def test_typos_point_to_the_common_spelling():
    s = pd.Series(["Bengaluru"] * 5 + ["Bengalur", "bengaluru", "Mysuru", "Mysuru", None])
    pairs = {(x["value"], x["suggestion"]) for x in suggest_corrections(s)}
    assert pairs == {("Bengalur", "Bengaluru"), ("bengaluru", "Bengaluru")}


def test_ties_are_not_guessed():
    assert suggest_corrections(pd.Series(["Delhi", "Dehli"])) == []


def test_apply_corrections_returns_a_fixed_copy():
    s = pd.Series(["Bengaluru"] * 5 + ["Bengalur", "bengaluru", "Mysuru", "Mysuru", None])
    fixed = apply_corrections(s, suggest_corrections(s))
    assert fixed.tolist()[:7] == ["Bengaluru"] * 7
    assert s.tolist()[5] == "Bengalur"


def test_endpoint_returns_suggestions_per_column(client):
    ds_id = upload(client).json()["id"]
    body = client.get(f"/api/datasets/{ds_id}/cleaning-suggestions").json()
    by_col = {item["column"]: item for item in body}
    assert by_col["age"]["imputation"]["strategy"] == "mean"
    assert by_col["age"]["imputation"]["missing"] == 1
    assert by_col["name"]["imputation"]["strategy"] == "none"
    assert by_col["city"]["corrections"] == [
        {"value": "Bengalur", "suggestion": "Bengaluru", "score": 94.1, "count": 1}
    ]


def test_endpoint_leaves_identifier_blanks_alone(client):
    csv = b"id,city\n1,A\n2,B\n,C\n4,D\n5,E\n6,F\n"
    ds_id = upload(client, csv).json()["id"]
    body = client.get(f"/api/datasets/{ds_id}/cleaning-suggestions").json()
    by_col = {item["column"]: item for item in body}
    assert by_col["id"]["imputation"]["strategy"] == "leave"


def test_endpoint_unknown_dataset_is_404(client):
    assert client.get("/api/datasets/nope/cleaning-suggestions").status_code == 404


def test_endpoint_does_not_modify_original(client):
    ds_id = upload(client).json()["id"]
    client.get(f"/api/datasets/{ds_id}/cleaning-suggestions")
    assert (settings.originals_dir / f"{ds_id}.csv").read_bytes() == CSV