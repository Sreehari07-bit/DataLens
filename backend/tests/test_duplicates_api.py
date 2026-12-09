from app.core.config import settings


def upload(client, content, name="data.csv"):
    return client.post("/api/datasets/upload", files={"file": (name, content, "text/csv")})


def test_exact_duplicate_rows_found(client):
    csv = b"name,age,city\nAsha,30,Bengaluru\nRavi,25,Mysuru\nRavi,25,Mysuru\n"
    ds_id = upload(client, csv).json()["id"]
    body = client.get(f"/api/datasets/{ds_id}/duplicates").json()
    assert body["exact"] == [{"rows": [1, 2], "values": ["Ravi", 25, "Mysuru"]}]


def test_near_duplicate_typo_found_in_city(client):
    csv = b"name,age,city\nAsha,30,Bengaluru\nRavi,25,Bengalur\nMeena,41,Mysuru\n"
    ds_id = upload(client, csv).json()["id"]
    body = client.get(f"/api/datasets/{ds_id}/duplicates").json()
    assert len(body["near"]["city"]) == 1
    assert body["near"]["city"][0]["rows"] == [0, 1]
    assert body["near"]["city"][0]["values"] == ["Bengaluru", "Bengalur"]
    assert body["near"]["name"] == []


def test_identifier_column_ignored_for_exact_match(client):
    csv = b"id,city\n1,Mysuru\n2,Mysuru\n3,Delhi\n"
    ds_id = upload(client, csv).json()["id"]
    body = client.get(f"/api/datasets/{ds_id}/duplicates").json()
    assert body["exact"] == [{"rows": [0, 1], "values": ["Mysuru"]}]


def test_unknown_dataset_is_404(client):
    assert client.get("/api/datasets/nope/duplicates").status_code == 404


def test_original_file_not_modified(client):
    csv = b"name,age,city\nAsha,30,Bengaluru\nRavi,25,Mysuru\nRavi,25,Mysuru\n"
    ds_id = upload(client, csv).json()["id"]
    client.get(f"/api/datasets/{ds_id}/duplicates")
    saved = settings.originals_dir / f"{ds_id}.csv"
    assert saved.read_bytes() == csv