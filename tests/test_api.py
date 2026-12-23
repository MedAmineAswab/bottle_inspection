
"""Tests de l'API Bottle Inspection (TP3)."""

import io

from fastapi.testclient import TestClient
from PIL import Image

from api.main import app

client = TestClient(app)


def create_test_image(image_format="PNG"):
    image = Image.new("RGB", (100, 100), color="white")
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    buffer.seek(0)
    return buffer


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_test_png():
    image = create_test_image("PNG")

    response = client.post(
        "/predict_test",
        files={"image": ("test.png", image, "image/png")}
    )

    assert response.status_code == 200
    data = response.json()
    assert "anomaly_score" in data


def test_predict_test_jpeg():
    image = create_test_image("JPEG")

    response = client.post(
        "/predict_test",
        files={"image": ("test.jpg", image, "image/jpeg")}
    )

    assert response.status_code == 200


def test_predict_test_empty_image():
    response = client.post(
        "/predict_test",
        files={"image": ("empty.png", b"", "image/png")}
    )

    assert response.status_code == 400


def test_predict_test_invalid_file():
    response = client.post(
        "/predict_test",
        files={"image": ("test.txt", b"Bonjour", "text/plain")}
    )

    assert response.status_code == 400


def test_predict_test_missing_image():
    response = client.post("/predict_test")

    assert response.status_code == 422


def test_predict_test_internal_error(monkeypatch):
    def fake_run_pipeline(*args, **kwargs):
        raise RuntimeError("Erreur de test")

    monkeypatch.setattr("api.main.run_pipeline", fake_run_pipeline)

    image = create_test_image("PNG")

    response = client.post(
        "/predict_test",
        files={"image": ("test.png", image, "image/png")}
    )

    assert response.status_code == 500


def test_predict_test_corrupted_image():
    """Vérifie le refus d'une image corrompue."""

    response = client.post(
        "/predict_test",
        files={
            "image": (
                "corrupted.png",
                b"ceci n'est pas une vraie image",
                "image/png"
            )
        }
    )

    assert response.status_code == 400


def test_predict_test_unsupported_format():
    """Vérifie le refus d'un format GIF."""

    image = create_test_image("GIF")

    response = client.post(
        "/predict_test",
        files={"image": ("test.gif", image, "image/gif")}
    )

    assert response.status_code == 400


def test_predict_test_internal_error_does_not_leak_details(monkeypatch):
    """Vérifie que l'erreur interne ne révèle pas de détails techniques."""

    def fake_run_pipeline(*args, **kwargs):
        raise RuntimeError("SECRET_INTERNAL_PATH")

    monkeypatch.setattr("api.main.run_pipeline", fake_run_pipeline)

    image = create_test_image("PNG")

    response = client.post(
        "/predict_test",
        files={"image": ("test.png", image, "image/png")}
    )

    assert response.status_code == 500
    assert "SECRET_INTERNAL_PATH" not in response.text
    assert "erreur interne" in response.json()["detail"].lower()
