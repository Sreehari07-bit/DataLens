CSV = (
    b"id,email,age,city\n"
    b"1,a@x.com,22,Bengaluru\n"
    b"2,b@x.com,25,Mysuru\n"
    b"3,c@x.com,31,Hubli\n"
    b"4,d@x.com,25,Mysuru\n"
    b"5,e@x.com,40,Hubli\n"
    b"6,f@x.com,35,Mysuru\n"
)


def upload(client):
    r = client.post("/api/datasets/upload", files={"file": ("people.csv", CSV, "text/csv")})
    return r.json()["id"]


def by_column(results):
    return {r["column"]: r for r in results}


def test_understanding_returns_one_result_per_column(client):
    ds_id = upload(client)
    r = client.get(f"/api/datasets/{ds_id}/understanding")
    assert r.status_code == 200
    cols = by_column(r.json())
    assert list(cols) == ["id", "email", "age", "city"]
    assert cols["id"]["semantic_type"] == "identifier"
    assert cols["email"]["semantic_type"] == "email"
    assert cols["age"]["semantic_type"] == "age"
    assert cols["city"]["needs_review"] is True
    assert cols["email"]["overridden"] is False


def test_unknown_dataset_404(client):
    assert client.get("/api/datasets/nope/understanding").status_code == 404


def test_override_replaces_guess_and_keeps_original(client):
    ds_id = upload(client)
    r = client.put(f"/api/datasets/{ds_id}/understanding",
                   json={"column": "city", "semantic_type": "category"})
    assert r.status_code == 200
    body = r.json()
    assert body["semantic_type"] == "category"
    assert body["confidence"] == 1.0
    assert body["overridden"] is True
    assert body["auto_guess"]["semantic_type"] == "geographic"
    again = by_column(client.get(f"/api/datasets/{ds_id}/understanding").json())
    assert again["city"]["semantic_type"] == "category"
    assert again["age"]["overridden"] is False


def test_override_can_be_changed_and_reversed(client):
    ds_id = upload(client)
    url = f"/api/datasets/{ds_id}/understanding"
    client.put(url, json={"column": "city", "semantic_type": "category"})
    client.put(url, json={"column": "city", "semantic_type": "person_name"})
    assert by_column(client.get(url).json())["city"]["semantic_type"] == "person_name"
    assert client.delete(url, params={"column": "city"}).status_code == 204
    assert by_column(client.get(url).json())["city"]["semantic_type"] == "geographic"
    assert client.delete(url, params={"column": "city"}).status_code == 404


def test_override_rejects_bad_input(client):
    ds_id = upload(client)
    url = f"/api/datasets/{ds_id}/understanding"
    assert client.put(url, json={"column": "nope", "semantic_type": "age"}).status_code == 404
    assert client.put(url, json={"column": "city", "semantic_type": "banana"}).status_code == 422
    assert client.put("/api/datasets/nope/understanding",
                      json={"column": "city", "semantic_type": "age"}).status_code == 404


def test_overrides_belong_to_one_dataset(client):
    first, second = upload(client), upload(client)
    client.put(f"/api/datasets/{first}/understanding",
               json={"column": "city", "semantic_type": "category"})
    other = by_column(client.get(f"/api/datasets/{second}/understanding").json())
    assert other["city"]["semantic_type"] == "geographic"