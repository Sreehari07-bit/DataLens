from app.feedback.ranking import acceptance_score, priority, rank_kinds, summarise_feedback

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


def post_feedback(client, ds_id, kind, decision, column="city"):
    return client.post("/api/feedback", json={
        "dataset_id": ds_id, "column": column, "kind": kind, "decision": decision,
    })


def test_score_starts_neutral_and_moves_slowly():
    assert acceptance_score(0, 0) == 0.5
    assert acceptance_score(1, 0) == 0.667
    assert acceptance_score(9, 1) == 0.833


def test_summary_counts_and_ignores_unknown_values():
    s = summarise_feedback([
        ("imputation", "accepted"), ("bogus", "accepted"), ("imputation", "maybe"),
    ])
    assert s["imputation"]["accepted"] == 1 and s["imputation"]["rejected"] == 0
    assert "bogus" not in s


def test_rank_orders_by_score():
    d = [("imputation", "accepted")] * 9 + [("imputation", "rejected")]
    d += [("correction", "accepted")] * 2 + [("correction", "rejected")] * 8
    assert rank_kinds(summarise_feedback(d)) == [
        "imputation", "anomaly", "duplicate", "correction",
    ]


def test_priority_uses_only_kinds_that_apply():
    s = summarise_feedback([("correction", "rejected")] * 8)
    nothing = {"imputation": {"strategy": "none"}, "corrections": []}
    typos = {"imputation": {"strategy": "none"}, "corrections": [{"value": "a"}]}
    both = {"imputation": {"strategy": "mean"}, "corrections": [{"value": "a"}]}
    assert priority(nothing, s) == 0.0
    assert priority(typos, s) == 0.1
    assert priority(both, s) == 0.5


def test_empty_summary_is_neutral(client):
    body = client.get("/api/feedback/summary").json()
    assert all(k["score"] == 0.5 for k in body["kinds"].values())
    assert body["ranking"] == ["anomaly", "duplicate", "imputation", "correction"]


def test_record_feedback(client):
    ds_id = upload(client).json()["id"]
    r = post_feedback(client, ds_id, "imputation", "accepted")
    assert r.status_code == 201 and r.json() == {"recorded": True}
    kinds = client.get("/api/feedback/summary").json()["kinds"]
    assert kinds["imputation"] == {"accepted": 1, "rejected": 0, "score": 0.667}


def test_feedback_rejects_bad_values(client):
    ds_id = upload(client).json()["id"]
    assert post_feedback(client, ds_id, "nonsense", "accepted").status_code == 422
    assert post_feedback(client, ds_id, "imputation", "maybe").status_code == 422


def test_feedback_unknown_dataset_is_404(client):
    assert post_feedback(client, "nope", "imputation", "accepted").status_code == 404


def test_feedback_reorders_cleaning_suggestions(client):
    ds_id = upload(client).json()["id"]
    url = f"/api/datasets/{ds_id}/cleaning-suggestions"
    before = [item["column"] for item in client.get(url).json()]
    assert before[:2] == ["age", "city"]
    for _ in range(8):
        post_feedback(client, ds_id, "imputation", "rejected", column="age")
    after = [item["column"] for item in client.get(url).json()]
    assert after[:2] == ["city", "age"]