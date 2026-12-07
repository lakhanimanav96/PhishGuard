import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok"}


def test_predict_homepage_vs_malware(client):
    ok = client.post("/api/predict", json={"url": "https://www.wikipedia.org"}).json()
    bad = client.post("/api/predict", json={"url": "http://185.215.113.117/dobre/processclass.exe"}).json()
    assert ok["verdict"] == "legitimate" and bad["verdict"] == "malicious"
    assert 0 <= ok["probability"] <= 1 and bad["probability"] > ok["probability"]
    assert len(bad["explanation"]["factors"]) > 0 and set(bad["models"]) == {"cnn", "lightgbm", "agree"}


def test_scheme_is_added_with_note(client):
    r = client.post("/api/predict", json={"url": "example.com"}).json()
    assert r["normalized_url"] == "https://example.com" and r["notes"]


def test_validation_errors(client):
    assert client.post("/api/predict", json={"url": "   "}).status_code == 422
    assert client.post("/api/predict", json={"url": "a" * 3000}).status_code == 422
    assert client.post("/api/predict/batch", json={"urls": []}).status_code == 422


def test_batch_and_csv(client):
    urls = ["https://www.google.com", "http://1.2.3.4:80/bin.sh", "https://www.google.com"]
    r = client.post("/api/predict/batch", json={"urls": urls}).json()
    assert r["count"] == 2                       # duplicates removed
    csv = client.post("/api/predict/batch.csv", json={"urls": urls})
    assert csv.headers["content-type"].startswith("text/csv") and csv.text.startswith("url,verdict")


def test_analytics_endpoints(client):
    info = client.get("/api/model-info").json()
    assert info["verdict_model"] == "LightGBM" and info["limitations"]
    m = client.get("/api/metrics").json()["models"]
    assert any(x["name"] == "Char-CNN" for x in m) and "f1" in m[0]["full"]
    assert "subsets" in client.get("/api/shap-importance").json()


def test_bare_domain_is_not_flagged_because_it_lacks_www(client):
    """Regression test for the 'www.' shortcut: bare and www hosts must agree for a well-known site."""
    a = client.post("/api/predict", json={"url": "https://paypal.com"}).json()
    b = client.post("/api/predict", json={"url": "https://www.paypal.com"}).json()
    assert a["verdict"] == b["verdict"] == "legitimate" and a["models"]["cnn"] < 0.5


def test_disagreement_marks_result_uncertain(client):
    r = client.post("/api/predict", json={"url": "https://github.com/lakhanimanav96/PhishGuard"}).json()
    if not r["models"]["agree"]:
        assert r["risk_level"] == "uncertain" and any("disagree" in n for n in r["notes"])
