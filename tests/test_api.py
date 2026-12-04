"""The FastAPI surface: health endpoints and the image upload route."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.routes import image_routes
from tests.conftest import make_image


@pytest.fixture()
def upload_dir(tmp_path, monkeypatch):
    """Point the upload route at a throw-away folder."""
    folder = tmp_path / "uploads"
    folder.mkdir()
    monkeypatch.setattr(image_routes, "UPLOAD_DIR", folder)
    return folder


@pytest.fixture()
def client(upload_dir):
    from backend.main import app

    with TestClient(app) as test_client:
        yield test_client


def _upload(client, name, content, content_type="image/png"):
    return client.post(
        "/upload-image", files={"file": (name, content, content_type)}
    )


def _png_bytes(width=120, height=90):
    import io

    buffer = io.BytesIO()
    make_image(width=width, height=height).save(buffer, format="PNG")
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# Root and health
# --------------------------------------------------------------------------- #


def test_home_reports_the_application_is_running(client):
    response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "Application is running"
    assert "Deepfake Detection System" in body["message"]


def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "application": "Deepfake Detection System",
    }


# --------------------------------------------------------------------------- #
# POST /upload-image
# --------------------------------------------------------------------------- #


def test_upload_accepts_a_png(client, upload_dir):
    response = _upload(client, "face.png", _png_bytes())

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["message"] == "Image uploaded successfully."
    assert body["validation"] == "Image is valid."


def test_upload_reports_the_preprocessed_dimensions(client):
    response = _upload(client, "face.png", _png_bytes(width=120, height=90))

    preprocessing = response.json()["preprocessing"]

    assert preprocessing == {"width": 224, "height": 224, "colour_mode": "RGB"}


def test_upload_stores_the_file_under_a_generated_name(client, upload_dir):
    response = _upload(client, "face.png", _png_bytes())

    filename = response.json()["filename"]
    assert filename.endswith(".png")
    assert filename != "face.png"
    assert (upload_dir / filename).is_file()


def test_upload_gives_each_request_a_unique_name(client, upload_dir):
    first = _upload(client, "face.png", _png_bytes()).json()["filename"]
    second = _upload(client, "face.png", _png_bytes()).json()["filename"]

    assert first != second
    assert len(list(upload_dir.iterdir())) == 2


def test_upload_keeps_the_original_extension(client):
    for suffix in (".png", ".jpg", ".jpeg", ".webp"):
        response = _upload(client, f"face{suffix}", _png_bytes(), "image/png")
        assert response.json()["filename"].endswith(suffix)


def test_upload_lowercases_the_extension(client):
    response = _upload(client, "face.PNG", _png_bytes())

    assert response.status_code == 200
    assert response.json()["filename"].endswith(".png")


@pytest.mark.parametrize("suffix", [".gif", ".bmp", ".tiff", ".txt", ".mp4", ""])
def test_upload_rejects_unsupported_formats(client, upload_dir, suffix):
    response = _upload(client, f"face{suffix}", _png_bytes())

    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported image format."
    assert list(upload_dir.iterdir()) == []


def test_upload_rejects_a_corrupted_image_and_deletes_it(client, upload_dir):
    response = _upload(client, "broken.png", b"not really a png")

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid or corrupted image."
    assert list(upload_dir.iterdir()) == []


def test_upload_rejects_a_truncated_image(client, upload_dir):
    data = _png_bytes()
    response = _upload(client, "cut.png", data[: len(data) // 3])

    assert response.status_code == 400
    assert list(upload_dir.iterdir()) == []


def test_upload_requires_a_file_part(client):
    response = client.post("/upload-image")

    assert response.status_code == 422


def test_upload_writes_the_exact_bytes_it_received(client, upload_dir):
    content = _png_bytes()

    filename = _upload(client, "face.png", content).json()["filename"]

    assert (upload_dir / filename).read_bytes() == content


def test_upload_accepts_a_jpeg_payload(client):
    import io

    buffer = io.BytesIO()
    make_image().convert("RGB").save(buffer, format="JPEG")

    response = _upload(client, "face.jpg", buffer.getvalue(), "image/jpeg")

    assert response.status_code == 200


def test_the_documented_routes_are_registered(client):
    paths = set(client.app.openapi()["paths"])

    assert {"/", "/health", "/upload-image"} <= paths
