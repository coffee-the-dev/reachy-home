"""Pure-ONNX openWakeWord streaming detector, download caching, and custom model validation."""

import hashlib
from types import SimpleNamespace
from pathlib import Path
from functools import partial
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest

import reachy_home.wake_word.openwakeword as oww_mod
from reachy_home.wake_word.openwakeword import (
    CHUNK_SAMPLES,
    OpenWakeWordDetector,
    save_custom_model,
    delete_custom_model,
    list_available_models,
)


def _mock_session(input_name: str, input_shape: list[int | str], runner: object) -> MagicMock:
    session = MagicMock()
    session.get_inputs.return_value = [SimpleNamespace(name=input_name, shape=input_shape)]
    session.get_outputs.return_value = [SimpleNamespace(name="out", shape=[1, 1])]
    session.run.side_effect = runner
    return session


def _build_detector(scores: list[float], *, threshold: float = 0.5) -> OpenWakeWordDetector:
    """Build an OpenWakeWordDetector backed by deterministic fake ONNX sessions."""
    mel_session = _mock_session(
        "input",
        [1, "samples"],
        lambda _out, inputs: [np.zeros((1, 1, max(8, inputs["input"].shape[1] // 160), 32), dtype=np.float32)],
    )
    emb_session = _mock_session(
        "input_1",
        ["batch", 76, 32, 1],
        lambda _out, inputs: [np.zeros((inputs["input_1"].shape[0], 1, 1, 96), dtype=np.float32)],
    )
    score_iter = iter(scores)
    classifier_session = _mock_session(
        "input",
        [1, 16, 96],
        lambda _out, _inputs: [np.array([[[next(score_iter, 0.0)]]], dtype=np.float32)],
    )
    return OpenWakeWordDetector(
        "hey_jarvis",
        threshold=threshold,
        mel_session=mel_session,
        embedding_session=emb_session,
        classifier_session=classifier_session,
    )


def test_streaming_chunks_warmup_threshold_and_reset() -> None:
    """Partial frames accumulate to 1280 samples, first 5 chunks are muted, and reset clears state."""
    detector = _build_detector([0.9, 0.9, 0.9, 0.9, 0.9, 0.4, 0.85], threshold=0.5)
    half = np.full(CHUNK_SAMPLES // 2, 100, dtype=np.int16)

    # First 5 full chunks (10 half-chunks) are suppressed during warmup even if the classifier scores 0.9.
    for _ in range(5):
        assert detector.process(half, 16000) is None
        assert detector.process(half, 16000) is None
        assert detector.last_score == 0.0

    # Chunk 6 scores 0.4 (< 0.5 threshold).
    assert detector.process(np.zeros(CHUNK_SAMPLES, dtype=np.int16), 16000) is None
    assert detector.last_score == pytest.approx(0.4)

    # Chunk 7 scores 0.85 (>= 0.5 threshold) -> fires.
    hit = detector.process(np.zeros(CHUNK_SAMPLES, dtype=np.int16), 16000)
    assert hit is not None
    assert hit.model == "hey_jarvis"
    assert hit.score == pytest.approx(0.85)

    # Raising threshold or resetting clears score and restores warmup.
    detector.set_threshold(0.95)
    assert detector.threshold == pytest.approx(0.95)
    detector.reset()
    assert detector.last_score == 0.0

    with pytest.raises(ValueError, match="16 kHz"):
        detector.process(half, 48000)


def test_downloads_verify_checksums_and_reuse_cache_offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Release assets download once with SHA-256 verification and reuse the cache offline afterwards."""
    payloads = {
        "melspectrogram.onnx": b"mel-bytes",
        "embedding_model.onnx": b"emb-bytes",
        "hey_jarvis_v0.1.onnx": b"jarvis-bytes",
    }

    def respond(request: httpx.Request) -> httpx.Response:
        filename = str(request.url).rsplit("/", 1)[-1]
        return httpx.Response(200, content=payloads[filename])

    download = MagicMock(side_effect=respond)
    monkeypatch.setattr(oww_mod, "cached_assets_path", lambda *_args: tmp_path)
    monkeypatch.setattr(
        oww_mod,
        "_FEATURE_MODELS",
        {name: hashlib.sha256(payloads[name]).hexdigest() for name in ("melspectrogram.onnx", "embedding_model.onnx")},
    )
    monkeypatch.setattr(
        oww_mod,
        "BUILTIN_MODELS",
        {
            "hey_jarvis": (
                "hey_jarvis_v0.1.onnx",
                hashlib.sha256(payloads["hey_jarvis_v0.1.onnx"]).hexdigest(),
                "Hey Jarvis",
            )
        },
    )
    monkeypatch.setattr(oww_mod.httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(download)))

    def fake_session(path: str, **_kwargs: object) -> MagicMock:
        if path.endswith("melspectrogram.onnx"):
            return _mock_session(
                "input",
                [1, "samples"],
                lambda _o, i: [np.zeros((1, 1, max(8, i["input"].shape[1] // 160), 32), dtype=np.float32)],
            )
        if path.endswith("embedding_model.onnx"):
            return _mock_session(
                "input_1",
                ["batch", 76, 32, 1],
                lambda _o, i: [np.zeros((i["input_1"].shape[0], 1, 1, 96), dtype=np.float32)],
            )
        return _mock_session("input", [1, 16, 96], lambda _o, _i: [np.zeros((1, 1, 1), dtype=np.float32)])

    monkeypatch.setattr(oww_mod.ort, "InferenceSession", fake_session)

    OpenWakeWordDetector("hey_jarvis", cache_dir=tmp_path)
    assert download.call_count == 3

    # Second load succeeds offline without downloading again.
    download.reset_mock()
    download.side_effect = httpx.ConnectError("offline")
    OpenWakeWordDetector("hey_jarvis", cache_dir=tmp_path)
    download.assert_not_called()

    # Checksum mismatch rejects download.
    (tmp_path / "hey_jarvis_v0.1.onnx").unlink()
    download.side_effect = lambda _req: httpx.Response(200, content=b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        OpenWakeWordDetector("hey_jarvis", cache_dir=tmp_path)


def test_custom_model_discovery_upload_validation_and_delete(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Custom .onnx models are validated, listed alongside built-ins, and deletable."""
    custom_dir = tmp_path / "wake_words"
    cache_dir = tmp_path / "cache"

    # Bad extension, bad name, and built-in collision are rejected before ONNX parsing.
    with pytest.raises(ValueError, match=r"\.onnx"):
        save_custom_model(custom_dir, "hey_reachy.tflite", b"data")
    with pytest.raises(ValueError, match="letters"):
        save_custom_model(custom_dir, "../bad name.onnx", b"data")
    with pytest.raises(ValueError, match="built-in"):
        save_custom_model(custom_dir, "hey_jarvis.onnx", b"data")

    # Wrong input shape is rejected.
    wrong_shape = _mock_session("x", [1, 16, 40], lambda _o, _i: [])
    monkeypatch.setattr(oww_mod.ort, "InferenceSession", lambda *_a, **_k: wrong_shape)
    with pytest.raises(ValueError, match="embedding size 96"):
        save_custom_model(custom_dir, "hey_reachy.onnx", b"onnx-bytes")

    # Valid openWakeWord-shaped ONNX model is saved and discovered.
    valid_session = _mock_session("x", [1, 16, 96], lambda _o, _i: [])
    monkeypatch.setattr(oww_mod.ort, "InferenceSession", lambda *_a, **_k: valid_session)
    saved = save_custom_model(custom_dir, "hey_reachy.onnx", b"valid-onnx")
    assert saved.id == "hey_reachy"
    assert saved.label == "Hey Reachy"
    assert saved.source == "custom"

    models = list_available_models(custom_dir, cache_dir=cache_dir)
    ids = [m.id for m in models]
    assert "hey_jarvis" in ids
    assert "hey_reachy" in ids

    with pytest.raises(ValueError, match="Built-in"):
        delete_custom_model(custom_dir, "hey_jarvis")

    delete_custom_model(custom_dir, "hey_reachy")
    assert "hey_reachy" not in [m.id for m in list_available_models(custom_dir, cache_dir=cache_dir)]
