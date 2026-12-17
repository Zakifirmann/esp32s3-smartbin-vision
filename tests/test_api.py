"""Tests for SmartBin Vision backend API, SQLite persistence, and ONNX inference."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import create_app
from backend.database import get_db_path, get_recent_logs, get_stats, init_db, insert_prediction
from backend.inference import (
    CLASSES,
    DEFAULT_MODEL_PATH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    InvalidImageError,
    SmartBinClassifier,
    preprocess_image,
)


def make_jpeg_bytes(color: tuple[int, int, int] = (128, 64, 32), size: tuple[int, int] = (320, 240)) -> bytes:
    """Create valid in-memory JPEG bytes for testing."""
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def make_stub_classifier(logits_by_call: list[list[float]] | None = None) -> SmartBinClassifier:
    """Create a dependency-injected SmartBinClassifier without requiring an ONNX file."""
    calls = {"idx": 0}
    sequence = logits_by_call or [[0.1, 0.2, 3.0, 0.4]]

    def fake_logits(tensor: np.ndarray) -> np.ndarray:
        assert tensor.shape == (1, 3, 224, 224)
        assert tensor.dtype == np.float32
        row = sequence[min(calls["idx"], len(sequence) - 1)]
        calls["idx"] += 1
        return np.array([row], dtype=np.float32)

    clf = SmartBinClassifier(
        model_path=Path("nonexistent_model.onnx"),
        metadata_path=Path("nonexistent_metadata.json"),
        logits_fn=fake_logits,
    )
    clf.model_version = "stub-mobilenetv2-test"
    return clf


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate SQLite DB path, capture dirs, and assets dir per test."""
    db_file = tmp_path / "test_smartbin.db"
    capture_dir = tmp_path / "esp32_test_set"
    captures_dir = tmp_path / "captures"
    assets_dir = tmp_path / "assets"
    monkeypatch.setenv("SMARTBIN_DB_PATH", str(db_file))
    monkeypatch.setenv("SMARTBIN_CAPTURE_DIR", str(capture_dir))
    monkeypatch.setenv("SMARTBIN_CAPTURES_DIR", str(captures_dir))
    monkeypatch.setenv("SMARTBIN_ASSETS_DIR", str(assets_dir))
    return {
        "db_file": db_file,
        "capture_dir": capture_dir,
        "captures_dir": captures_dir,
        "assets_dir": assets_dir,
    }


def test_preprocess_contract_exact_shape_and_imagenet_norm():
    assert CLASSES == ["cardboard", "metal", "paper", "plastic"]
    # Solid white PNG (255, 255, 255) -> normalized values equal (1.0 - mean) / std
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(255, 255, 255)).save(buf, format="PNG")
    tensor = preprocess_image(buf.getvalue())

    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    for ch in range(3):
        expected = (1.0 - IMAGENET_MEAN[ch]) / IMAGENET_STD[ch]
        assert np.allclose(tensor[0, ch, :, :], expected, atol=1e-5)


def test_preprocess_rejects_corrupt_bytes():
    with pytest.raises(InvalidImageError):
        preprocess_image(b"not-a-valid-image-payload")
    with pytest.raises(InvalidImageError):
        preprocess_image(b"")


def test_database_env_var_and_sql_aggregation(isolated_env):
    db_file = isolated_env["db_file"]
    assert get_db_path() == db_file

    init_db()
    id1 = insert_prediction(
        "esp32s3-cam-01",
        "plastic",
        0.90,
        12.0,
        {"cardboard": 0.02, "metal": 0.03, "paper": 0.05, "plastic": 0.90},
    )
    id2 = insert_prediction(
        "esp32s3-cam-01",
        "plastic",
        0.80,
        18.0,
        {"cardboard": 0.05, "metal": 0.05, "paper": 0.10, "plastic": 0.80},
    )
    id3 = insert_prediction(
        "esp32s3-cam-02",
        "metal",
        0.75,
        15.0,
        {"cardboard": 0.10, "metal": 0.75, "paper": 0.10, "plastic": 0.05},
    )

    logs = get_recent_logs(limit=2)
    assert [row["id"] for row in logs] == [id3, id2]
    assert logs[0]["device_id"] == "esp32s3-cam-02"
    assert logs[1]["probabilities"]["plastic"] == pytest.approx(0.80)
    assert id1 < id2 < id3

    stats = get_stats()
    assert stats["total_predictions"] == 3
    assert stats["avg_inference_ms"] == pytest.approx(15.0, abs=1e-3)
    by_class = {row["predicted_class"]: row for row in stats["by_class"]}
    assert by_class["plastic"]["count"] == 2
    assert by_class["plastic"]["avg_confidence"] == pytest.approx(0.85, abs=1e-5)
    assert by_class["plastic"]["avg_inference_ms"] == pytest.approx(15.0, abs=1e-3)
    assert by_class["metal"]["count"] == 1
    assert by_class["metal"]["avg_confidence"] == pytest.approx(0.75, abs=1e-5)


def test_health_unloaded_and_loaded(isolated_env):
    unloaded_clf = SmartBinClassifier(
        model_path=isolated_env["db_file"].parent / "missing.onnx",
        metadata_path=isolated_env["db_file"].parent / "missing.json",
    )
    app_unloaded = create_app(classifier=unloaded_clf)
    with TestClient(app_unloaded) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is False
        assert body["classes"] == CLASSES

        # Valid image when model is not loaded returns 503
        pred_resp = client.post(
            "/predict",
            files={"file": ("frame.jpg", make_jpeg_bytes(), "image/jpeg")},
        )
        assert pred_resp.status_code == 503

    app_loaded = create_app(classifier=make_stub_classifier())
    with TestClient(app_loaded) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "ok",
            "model_loaded": True,
            "model_version": "stub-mobilenetv2-test",
            "classes": CLASSES,
        }


def test_predict_logs_and_stats_endpoints(isolated_env):
    clf = make_stub_classifier(
        logits_by_call=[
            [5.0, 0.0, 0.0, 0.0],  # cardboard
            [0.0, 0.0, 0.0, 4.0],  # plastic
            [0.0, 0.0, 0.0, 2.0],  # plastic
        ]
    )
    app = create_app(classifier=clf)
    jpg = make_jpeg_bytes()

    with TestClient(app) as client:
        # Default device_id
        r1 = client.post("/predict", files={"file": ("a.jpg", jpg, "image/jpeg")})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["log_id"] == 1
        assert d1["device_id"] == "esp32s3-cam-01"
        assert d1["predicted_class"] == "cardboard"
        assert d1["confidence"] > 0.9
        assert pytest.approx(sum(d1["probabilities"].values()), abs=1e-4) == 1.0
        assert isinstance(d1["inference_ms"], float)
        assert isinstance(d1["timestamp"], str)
        assert d1["image_url"] == "/images/1"

        # Query param device_id
        r2 = client.post(
            "/predict?device_id=esp32s3-query",
            files={"file": ("b.jpg", jpg, "image/jpeg")},
        )
        assert r2.status_code == 200
        assert r2.json()["device_id"] == "esp32s3-query"
        assert r2.json()["predicted_class"] == "plastic"

        # Form field device_id
        r3 = client.post(
            "/predict",
            data={"device_id": "esp32s3-form"},
            files={"file": ("c.jpg", jpg, "image/jpeg")},
        )
        assert r3.status_code == 200
        assert r3.json()["device_id"] == "esp32s3-form"
        assert r3.json()["predicted_class"] == "plastic"

        # Verify /logs newest-first order, limit, and image_url
        logs_resp = client.get("/logs?limit=2")
        assert logs_resp.status_code == 200
        logs = logs_resp.json()
        assert len(logs) == 2
        assert [row["id"] for row in logs] == [3, 2]
        assert logs[0]["image_url"] == "/images/3"
        assert logs[1]["image_url"] == "/images/2"

        # Verify /stats SQL GROUP BY aggregation
        stats_resp = client.get("/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["total_predictions"] == 3
        by_class = {row["predicted_class"]: row for row in stats["by_class"]}
        assert by_class["plastic"]["count"] == 2
        assert by_class["cardboard"]["count"] == 1


def test_predict_invalid_image_returns_400(isolated_env):
    app = create_app(classifier=make_stub_classifier())
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("bad.jpg", b"not-a-jpeg", "image/jpeg")},
        )
        assert resp.status_code == 400


def test_capture_endpoint_save_and_validation(isolated_env):
    app = create_app(classifier=make_stub_classifier())
    jpg = make_jpeg_bytes(color=(10, 120, 200))

    with TestClient(app) as client:
        r1 = client.post(
            "/capture?label=metal",
            files={"file": ("cap1.jpg", jpg, "image/jpeg")},
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["label"] == "metal"
        assert b1["count_for_label"] == 1
        assert Path(b1["saved_path"]).is_file()
        assert Path(b1["saved_path"]).parent.name == "metal"

        r2 = client.post(
            "/capture?label=metal",
            files={"file": ("cap2.jpg", jpg, "image/jpeg")},
        )
        assert r2.status_code == 200
        assert r2.json()["count_for_label"] == 2

        # Invalid label -> 400
        r_bad_label = client.post(
            "/capture?label=glass",
            files={"file": ("cap3.jpg", jpg, "image/jpeg")},
        )
        assert r_bad_label.status_code == 400

        # Corrupt image -> 400
        r_bad_img = client.post(
            "/capture?label=paper",
            files={"file": ("bad.jpg", b"corrupt-bytes", "image/jpeg")},
        )
        assert r_bad_img.status_code == 400


def test_dashboard_html_served(isolated_env):
    app = create_app(classifier=make_stub_classifier())
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "/stats" in resp.text
        assert "/logs" in resp.text
        assert "/latest" in resp.text
        assert "/latest-image" in resp.text
        assert "/save-doc-snapshot" in resp.text
        assert "Pause Live Refresh" in resp.text
        assert "Flip 180" in resp.text
        assert "Clear All History" in resp.text
        assert "DELETE" in resp.text


def test_latest_images_and_doc_snapshot_endpoints(isolated_env):
    clf = make_stub_classifier(
        logits_by_call=[
            [0.2, 4.5, 0.1, 0.3],  # metal
            [0.1, 0.2, 5.0, 0.3],  # paper
        ]
    )
    app = create_app(
        classifier=clf,
        captures_dir=isolated_env["captures_dir"],
        assets_dir=isolated_env["assets_dir"],
    )
    jpg_first = make_jpeg_bytes((20, 40, 60), size=(320, 240))
    jpg_second = make_jpeg_bytes((200, 180, 160), size=(320, 240))

    with TestClient(app) as client:
        # Before any capture exists
        r_latest_empty = client.get("/latest")
        assert r_latest_empty.status_code == 200
        assert r_latest_empty.json() == {"available": False}

        assert client.get("/latest-image").status_code == 404
        assert client.get("/images/999").status_code == 404
        assert client.post("/save-doc-snapshot").status_code == 404

        # First prediction persists log_1.jpg and latest.jpg
        p1 = client.post("/predict", files={"file": ("cam1.jpg", jpg_first, "image/jpeg")})
        assert p1.status_code == 200
        assert p1.json()["image_url"] == "/images/1"

        img1 = client.get("/images/1")
        assert img1.status_code == 200
        assert img1.headers["content-type"] == "image/jpeg"
        assert img1.headers["cache-control"] == "no-store"
        assert img1.content == jpg_first

        latest_img1 = client.get("/latest-image")
        assert latest_img1.status_code == 200
        assert latest_img1.headers["cache-control"] == "no-store"
        assert latest_img1.content == jpg_first

        # Second prediction updates latest.jpg atomically while keeping log_1.jpg
        p2 = client.post("/predict", files={"file": ("cam2.jpg", jpg_second, "image/jpeg")})
        assert p2.status_code == 200
        assert p2.json()["image_url"] == "/images/2"
        assert client.get("/images/1").content == jpg_first
        assert client.get("/images/2").content == jpg_second
        assert client.get("/latest-image").content == jpg_second

        r_latest = client.get("/latest")
        assert r_latest.status_code == 200
        latest_data = r_latest.json()
        assert latest_data["available"] is True
        assert latest_data["id"] == 2
        assert latest_data["predicted_class"] == "paper"
        assert latest_data["image_url"] == "/images/2"
        assert isinstance(latest_data["probabilities"], dict)

        # Save annotated documentation snapshot into isolated assets_dir
        snap_resp = client.post("/save-doc-snapshot")
        assert snap_resp.status_code == 200
        snap = snap_resp.json()
        assert snap["predicted_class"] == "paper"
        assert snap["filename"].startswith("live_demo_paper_")
        assert snap["filename"].endswith(".png")
        saved_file = Path(snap["saved_path"])
        assert saved_file.is_file()
        assert saved_file.parent == isolated_env["assets_dir"]
        with Image.open(saved_file) as png:
            assert png.format == "PNG"
            assert png.width == 640
            assert png.height == 480 + 56

        # If a log file is missing on disk, /logs returns image_url=None
        (isolated_env["captures_dir"] / "log_1.jpg").unlink()
        logs = client.get("/logs?limit=5").json()
        by_id = {row["id"]: row for row in logs}
        assert by_id[2]["image_url"] == "/images/2"
        assert by_id[1]["image_url"] is None


def test_delete_single_log_and_latest_sync(isolated_env):
    clf = make_stub_classifier(
        logits_by_call=[
            [5.0, 0.0, 0.0, 0.0],
            [0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0],
        ]
    )
    app = create_app(
        classifier=clf,
        captures_dir=isolated_env["captures_dir"],
        assets_dir=isolated_env["assets_dir"],
    )
    jpg1 = make_jpeg_bytes((10, 20, 30))
    jpg2 = make_jpeg_bytes((40, 50, 60))
    jpg3 = make_jpeg_bytes((70, 80, 90))

    with TestClient(app) as client:
        assert client.delete("/logs/999").status_code == 404

        assert client.post("/predict", files={"file": ("1.jpg", jpg1, "image/jpeg")}).status_code == 200
        assert client.post("/predict", files={"file": ("2.jpg", jpg2, "image/jpeg")}).status_code == 200
        assert client.post("/predict", files={"file": ("3.jpg", jpg3, "image/jpeg")}).status_code == 200
        assert client.get("/latest-image").content == jpg3

        # Delete newest (#3) -> latest.jpg syncs to #2
        del3 = client.delete("/logs/3")
        assert del3.status_code == 200
        assert del3.json() == {"deleted_id": 3, "status": "deleted"}
        assert not (isolated_env["captures_dir"] / "log_3.jpg").exists()
        assert client.get("/images/3").status_code == 404
        assert client.get("/latest-image").content == jpg2
        assert client.get("/latest").json()["id"] == 2
        assert client.get("/stats").json()["total_predictions"] == 2

        # Delete older (#1) -> latest.jpg stays #2
        del1 = client.delete("/logs/1")
        assert del1.status_code == 200
        assert not (isolated_env["captures_dir"] / "log_1.jpg").exists()
        assert client.get("/latest-image").content == jpg2

        # Delete last remaining (#2) -> latest.jpg removed, /latest unavailable
        del2 = client.delete("/logs/2")
        assert del2.status_code == 200
        assert not (isolated_env["captures_dir"] / "latest.jpg").exists()
        assert client.get("/latest-image").status_code == 404
        assert client.get("/latest").json() == {"available": False}
        assert client.get("/stats").json()["total_predictions"] == 0


def test_clear_all_logs_resets_db_and_captures(isolated_env):
    clf = make_stub_classifier(
        logits_by_call=[
            [5.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
            [0.0, 5.0, 0.0, 0.0],
        ]
    )
    app = create_app(
        classifier=clf,
        capture_dir=isolated_env["capture_dir"],
        captures_dir=isolated_env["captures_dir"],
        assets_dir=isolated_env["assets_dir"],
    )
    isolated_env["assets_dir"].mkdir(parents=True, exist_ok=True)
    asset_sentinel = isolated_env["assets_dir"] / "benchmark_comparison.png"
    asset_sentinel.write_bytes(b"keep-asset")

    (isolated_env["capture_dir"] / "metal").mkdir(parents=True, exist_ok=True)
    test_set_sentinel = isolated_env["capture_dir"] / "metal" / "keep.jpg"
    test_set_sentinel.write_bytes(b"keep-testset")

    jpg = make_jpeg_bytes((100, 110, 120))
    with TestClient(app) as client:
        assert client.post("/predict", files={"file": ("a.jpg", jpg, "image/jpeg")}).status_code == 200
        assert client.post("/predict", files={"file": ("b.jpg", jpg, "image/jpeg")}).status_code == 200

        clr = client.delete("/logs")
        assert clr.status_code == 200
        assert clr.json() == {"deleted_count": 2, "status": "cleared"}

        assert client.get("/stats").json()["total_predictions"] == 0
        assert client.get("/logs").json() == []
        assert client.get("/latest").json() == {"available": False}
        assert client.get("/latest-image").status_code == 404
        assert not (isolated_env["captures_dir"] / "latest.jpg").exists()
        assert list(isolated_env["captures_dir"].glob("log_*.jpg")) == []

        # Protected directories must remain untouched
        assert asset_sentinel.read_bytes() == b"keep-asset"
        assert test_set_sentinel.read_bytes() == b"keep-testset"

        # Sequence resets cleanly after clear
        nxt = client.post("/predict", files={"file": ("c.jpg", jpg, "image/jpeg")})
        assert nxt.status_code == 200
        assert nxt.json()["log_id"] == 1


def test_metadata_loaded_when_present(isolated_env, tmp_path: Path):
    meta_file = tmp_path / "meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "classes": CLASSES,
                "input_size": [224, 224],
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "model_version": "mobilenetv2-aug-v1",
            }
        ),
        encoding="utf-8",
    )
    clf = SmartBinClassifier(
        model_path=tmp_path / "missing.onnx",
        metadata_path=meta_file,
        logits_fn=lambda t: np.array([[1.0, 2.0, 0.5, 0.1]], dtype=np.float32),
    )
    assert clf.model_version == "mobilenetv2-aug-v1"
    assert clf.classes == CLASSES


def test_real_onnx_model_smoke(isolated_env):
    if not DEFAULT_MODEL_PATH.is_file():
        pytest.skip(f"Real ONNX model not present yet at {DEFAULT_MODEL_PATH}")

    clf = SmartBinClassifier()
    assert clf.model_loaded is True
    assert clf.classes == CLASSES

    app = create_app(classifier=clf)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        resp = client.post(
            "/predict",
            files={"file": ("smoke.jpg", make_jpeg_bytes((180, 140, 100)), "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["predicted_class"] in CLASSES
        assert 0.0 < data["confidence"] <= 1.0
        assert set(data["probabilities"].keys()) == set(CLASSES)
        assert pytest.approx(sum(data["probabilities"].values()), abs=1e-4) == 1.0
        assert data["inference_ms"] >= 0.0
