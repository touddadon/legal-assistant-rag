import os

os.environ["DATABASE_URL"] = "sqlite:///./test_legal.db"
os.environ["API_KEY"] = "test-key"

from fastapi.testclient import TestClient
from app.main import app


def test_health():
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_workspace():
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "Pravo" in response.text


def test_authentication():
    with TestClient(app) as client:
        assert client.get("/documents").status_code == 401
        assert client.get("/documents", headers={"x-api-key": "test-key"}).status_code == 200


def test_upload_search_and_delete():
    with TestClient(app) as client:
        headers = {"x-api-key": "test-key"}
        response = client.post("/documents", headers=headers, files={"file": ("law.txt", b"Article 1. Bank may request a report.")})
        assert response.status_code == 201
        document_id = response.json()["id"]
        search = client.post("/search", headers=headers, json={"query": "Bank request report"})
        assert search.status_code == 200
        assert search.json()["results"]
        assert client.delete(f"/documents/{document_id}", headers=headers).status_code == 204
