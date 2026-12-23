
"""Tests de l'API Bottle Inspection (TP3)."""

import io

from fastapi.testclient import TestClient
from PIL import Image

from api.main import app

client = TestClient(app)


def create_test_image(image_format="PNG", color="white"):
    """Crée une image de test et retourne ses octets."""
    image = Image.new("RGB", (100, 100), color=color)

    buffer = io.BytesIO()
    image.save(buffer, format=image_format)

    return buffer.getvalue()


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_test_png():
    image_bytes = create_test_image("PNG")

    response = client.post(
        "/predict_test",
        files={"image": ("test.png", image_bytes, "image/png")}
    )

    assert response.status_code == 200
    assert "anomaly_score" in response.json()


def test_predict_test_jpeg():
    image_bytes = create_test_image("JPEG")

    response = client.post(
        "/predict_test",
        files={"image": ("test.jpg", image_bytes, "image/jpeg")}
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
    
    monkeypatch.setattr(
    "api.main.predict_test",
    fake_run_pipeline
)
    image_bytes = create_test_image("PNG")

    response = client.post(
        "/predict_test",
        files={"image": ("test.png", image_bytes, "image/png")}
    )

    assert response.status_code == 500


def test_predict_test_corrupted_image():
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
    image_bytes = create_test_image("GIF")

    response = client.post(
        "/predict_test",
        files={"image": ("test.gif", image_bytes, "image/gif")}
    )

    assert response.status_code == 400


def test_predict_test_internal_error_does_not_leak_details(monkeypatch):
    def fake_run_pipeline(*args, **kwargs):
        raise RuntimeError("SECRET_INTERNAL_PATH")

    monkeypatch.setattr(
        "api.main.predict_test",
        fake_run_pipeline
    )
    image_bytes = create_test_image("PNG")

    response = client.post(
        "/predict_test",
        files={"image": ("test.png", image_bytes, "image/png")}
    )

    assert response.status_code == 500
    assert "SECRET_INTERNAL_PATH" not in response.text
    assert "erreur interne" in response.json()["detail"].lower()
