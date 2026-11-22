from app.core.config import settings

CSV = b"name,age,city\nAsha,30,Bengaluru\nRavi,25,Mysuru\nRavi,25,Mysuru\n"


def upload(client, content=CSV, name="people.csv"):
    return client.post("/api/datasets/upload", files={"file": (name, content, "text/csv")})


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_upload_saves_original_untouched(client):
    r = upload(client)
    assert r.status_code == 201
    body = r.json()
    assert body["n_rows"] == 3 and body["n_columns"] == 3
    assert "stored_filename" not in body
    saved = settings.originals_dir / f"{body['id']}.csv"
    assert saved.read_bytes() == CSV


def test_bad_files_rejected(client):
    assert upload(client, CSV, "evil.exe").status_code == 400
    assert upload(client, b"", "empty.csv").status_code == 400
    assert upload(client, b"a,b\n", "header_only.csv").status_code == 400
    assert upload(client, b"not a zip", "fake.xlsx").status_code == 400
    assert client.get("/api/datasets").json() == []


def test_oversize_rejected(client, monkeypatch):
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    assert upload(client).status_code == 400


def test_path_traversal_name_neutralised(client):
    r = upload(client, CSV, "../../evil.csv")
    assert r.status_code == 201
    assert r.json()["original_filename"] == "evil.csv"


def test_list_detail_profile(client):
    ds_id = upload(client).json()["id"]
    assert len(client.get("/api/datasets").json()) == 1
    detail = client.get(f"/api/datasets/{ds_id}").json()
    assert detail["preview"]["columns"] == ["name", "age", "city"]
    profile = client.get(f"/api/datasets/{ds_id}/profile").json()
    assert profile["exact_duplicate_rows"] == 1


def test_unknown_dataset_404(client):
    assert client.get("/api/datasets/nope").status_code == 404
    assert client.get("/api/datasets/nope/profile").status_code == 404