import pandas as pd
import pytest

from app.cleaning.actions import apply_action, apply_history
from app.core.config import settings

CSV = (
    b"name,age,city\n"
    b"Asha,30,Bengaluru\n"
    b"Ravi,,Bengaluru\n"
    b"Meena,40,Mysuru\n"
    b"Kiran,30,Mysuru\n"
)
IMPUTE_AGE = {"column": "age", "strategy": "mean"}
DROP_BY_CITY = {"columns": ["city"]}


def upload(client, content=CSV, name="data.csv"):
    return client.post("/api/datasets/upload", files={"file": (name, content, "text/csv")})


def post_action(client, ds_id, kind, params):
    return client.post(f"/api/datasets/{ds_id}/actions", json={"kind": kind, "params": params})


def get_version(client, ds_id, version):
    return client.get(f"/api/datasets/{ds_id}/versions/{version}")


def test_apply_action_does_not_modify_input():
    df = pd.DataFrame({"age": [10, None, 12]})
    before = df.copy()
    out = apply_action(df, "impute", IMPUTE_AGE)
    assert df.equals(before)
    assert out["age"].tolist() == [10.0, 11.0, 12.0]


def test_apply_action_correct_uses_approved_pairs():
    df = pd.DataFrame({"city": ["Bengaluru", "Bengalur"]})
    pairs = [{"value": "Bengalur", "suggestion": "Bengaluru"}]
    out = apply_action(df, "correct", {"column": "city", "suggestions": pairs})
    assert out["city"].tolist() == ["Bengaluru", "Bengaluru"]
    assert df["city"].tolist() == ["Bengaluru", "Bengalur"]


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        apply_action(pd.DataFrame({"a": [1]}), "explode", {})


def test_apply_history_replays_in_order():
    df = pd.DataFrame({"age": [10, None, 12], "city": ["A", "A", "B"]})
    out = apply_history(df, [("impute", IMPUTE_AGE), ("drop_duplicates", DROP_BY_CITY)])
    assert out["age"].tolist() == [10.0, 12.0]
    assert out["city"].tolist() == ["A", "B"]


def test_history_starts_empty(client):
    ds_id = upload(client).json()["id"]
    assert client.get(f"/api/datasets/{ds_id}/history").json() == []


def test_actions_are_recorded_in_order(client):
    ds_id = upload(client).json()["id"]
    assert post_action(client, ds_id, "impute", IMPUTE_AGE).json() == {"step": 1}
    assert post_action(client, ds_id, "drop_duplicates", DROP_BY_CITY).json() == {"step": 2}
    history = client.get(f"/api/datasets/{ds_id}/history").json()
    assert [(h["step"], h["kind"]) for h in history] == [(1, "impute"), (2, "drop_duplicates")]
    assert history[0]["params"] == IMPUTE_AGE


def test_versions_replay_the_history(client):
    ds_id = upload(client).json()["id"]
    post_action(client, ds_id, "impute", IMPUTE_AGE)
    post_action(client, ds_id, "drop_duplicates", DROP_BY_CITY)
    v0 = get_version(client, ds_id, 0).json()
    v1 = get_version(client, ds_id, 1).json()
    v2 = get_version(client, ds_id, 2).json()
    assert (v0["n_rows"], v0["missing_values"]) == (4, 1)
    assert (v1["n_rows"], v1["missing_values"]) == (4, 0)
    assert (v2["n_rows"], v2["missing_values"]) == (2, 0)
    assert get_version(client, ds_id, 3).status_code == 404
    assert get_version(client, ds_id, -1).status_code == 404


def test_undo_removes_the_last_action(client):
    ds_id = upload(client).json()["id"]
    post_action(client, ds_id, "impute", IMPUTE_AGE)
    post_action(client, ds_id, "drop_duplicates", DROP_BY_CITY)
    assert client.delete(f"/api/datasets/{ds_id}/actions/last").status_code == 204
    assert len(client.get(f"/api/datasets/{ds_id}/history").json()) == 1
    assert get_version(client, ds_id, 2).status_code == 404
    assert client.delete(f"/api/datasets/{ds_id}/actions/last").status_code == 204
    assert client.delete(f"/api/datasets/{ds_id}/actions/last").status_code == 404


def test_bad_actions_are_rejected_and_not_saved(client):
    ds_id = upload(client).json()["id"]
    bad = [
        ("impute", {"column": "nope", "strategy": "mean"}),
        ("impute", {"column": "age", "strategy": "banana"}),
        ("impute", {"column": "age"}),
        ("impute", {"column": "name", "strategy": "mean"}),
        ("explode", {}),
    ]
    for kind, params in bad:
        assert post_action(client, ds_id, kind, params).status_code == 422
    assert client.get(f"/api/datasets/{ds_id}/history").json() == []


def test_unknown_dataset_is_404(client):
    assert post_action(client, "nope", "impute", IMPUTE_AGE).status_code == 404
    assert client.get("/api/datasets/nope/history").status_code == 404
    assert get_version(client, "nope", 0).status_code == 404
    assert client.delete("/api/datasets/nope/actions/last").status_code == 404


def test_original_file_is_never_modified(client):
    ds_id = upload(client).json()["id"]
    post_action(client, ds_id, "impute", IMPUTE_AGE)
    post_action(client, ds_id, "drop_duplicates", DROP_BY_CITY)
    get_version(client, ds_id, 2)
    assert (settings.originals_dir / f"{ds_id}.csv").read_bytes() == CSV