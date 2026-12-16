"""Pure-ONNX openWakeWord detector and model store (zero extra dependencies)."""

import re
import hashlib
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from huggingface_hub import cached_assets_path

from reachy_home.wake_word.detector import WakeDetection, WakeModelInfo


logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80 ms at 16 kHz, fixed by openWakeWord's mel/embedding pipeline
_MEL_CONTEXT_SAMPLES = 160 * 3  # 30 ms overlap required by openWakeWord's melspectrogram model
_MEL_WINDOW_FRAMES = 76
_MEL_MAX_FRAMES = 970  # ~10 s of mel history
_EMBEDDING_DIM = 96
_FEATURE_MAX_FRAMES = 120  # ~10 s of embedding history
_WARMUP_CHUNKS = 5  # openWakeWord suppresses predictions for the first 5 chunks after reset
_MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MiB cap for custom ONNX wake word uploads

CUSTOM_MODELS_DIRNAME = "wake_words"
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

_RELEASE_TAG = "v0.5.1"
_RELEASE_BASE_URL = f"https://github.com/dscripka/openWakeWord/releases/download/{_RELEASE_TAG}"

_FEATURE_MODELS: dict[str, str] = {
    "melspectrogram.onnx": "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    "embedding_model.onnx": "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
}

# Built-in openWakeWord v0.1 ONNX models: model_id -> (release filename, sha256, display label).
BUILTIN_MODELS: dict[str, tuple[str, str, str]] = {
    "hey_jarvis": (
        "hey_jarvis_v0.1.onnx",
        "94a13cfe60075b132f6a472e7e462e8123ee70861bc3fb58434a73712ee0d2cb",
        "Hey Jarvis",
    ),
    "alexa": (
        "alexa_v0.1.onnx",
        "6ff566a01d12670e8d9e3c59da32651db1575d17272a601b7f8a39283dfbae3e",
        "Alexa",
    ),
    "hey_mycroft": (
        "hey_mycroft_v0.1.onnx",
        "c2a311e8fa1338de89c31b3b46dc4dffd4af2f9a8d6ddead48893c2d301b1f18",
        "Hey Mycroft",
    ),
    "hey_rhasspy": (
        "hey_rhasspy_v0.1.onnx",
        "5a9b3ed3be2910e35780e097905aa9f35a9c10038df47914cf2b3ec4d670f6ea",
        "Hey Rhasspy",
    ),
}


def resolve_custom_models_dir(instance_path: str | Path | None) -> Path:
    """Return the writable directory holding user-supplied openWakeWord ``.onnx`` files."""
    if instance_path is None:
        return Path("external_content") / CUSTOM_MODELS_DIRNAME
    return Path(instance_path) / CUSTOM_MODELS_DIRNAME


def _cache_dir() -> Path:
    return Path(cached_assets_path("reachy_home", "openwakeword", _RELEASE_TAG))


def _ensure_release_file(filename: str, checksum: str, cache_dir: Path) -> Path:
    cached_file = cache_dir / filename
    if cached_file.is_file():
        if hashlib.sha256(cached_file.read_bytes()).hexdigest() == checksum:
            return cached_file
        logger.warning("Cached openWakeWord file failed checksum verification: %s", cached_file)

    logger.info("Downloading openWakeWord model file: %s", filename)
    url = f"{_RELEASE_BASE_URL}/{filename}"
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        response = client.get(url)
        response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != checksum:
        raise ValueError(f"Downloaded openWakeWord file failed checksum verification: {filename}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    download = NamedTemporaryFile(dir=cache_dir, delete=False)
    download_path = Path(download.name)
    try:
        with download:
            download.write(response.content)
        download_path.replace(cached_file)
    finally:
        download_path.unlink(missing_ok=True)
    return cached_file


def _single_thread_session(model_path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])


def _format_label(model_id: str) -> str:
    return " ".join(part.capitalize() for part in re.split(r"[_-]+", model_id) if part) or model_id


def list_available_models(custom_dir: Path | None = None, *, cache_dir: Path | None = None) -> list[WakeModelInfo]:
    """Return built-in openWakeWord models followed by discovered custom ``.onnx`` files."""
    resolved_cache = cache_dir or _cache_dir()
    models: list[WakeModelInfo] = [
        WakeModelInfo(
            id=model_id,
            label=label,
            source="builtin",
            cached=(resolved_cache / filename).is_file(),
        )
        for model_id, (filename, _checksum, label) in BUILTIN_MODELS.items()
    ]
    if custom_dir is None or not custom_dir.is_dir():
        return models
    for path in sorted(custom_dir.glob("*.onnx")):
        if not path.is_file() or path.name.startswith("."):
            continue
        model_id = path.stem
        if model_id in BUILTIN_MODELS or not _MODEL_NAME_RE.fullmatch(model_id):
            continue
        models.append(WakeModelInfo(id=model_id, label=_format_label(model_id), source="custom", cached=True))
    return models


def resolve_model_path(
    model_id: str,
    custom_dir: Path | None = None,
    *,
    cache_dir: Path | None = None,
) -> Path:
    """Resolve a built-in model ID (downloading if needed), custom model ID, or explicit ``.onnx`` path."""
    if model_id in BUILTIN_MODELS:
        filename, checksum, _label = BUILTIN_MODELS[model_id]
        return _ensure_release_file(filename, checksum, cache_dir or _cache_dir())

    if custom_dir is not None and _MODEL_NAME_RE.fullmatch(model_id):
        candidate = custom_dir / f"{model_id}.onnx"
        if candidate.is_file():
            return candidate

    explicit = Path(model_id).expanduser()
    if explicit.suffix.lower() == ".onnx" and explicit.is_file():
        return explicit

    raise FileNotFoundError(f"Unknown wake word model {model_id!r}")


def validate_custom_model_bytes(payload: bytes) -> int:
    """Verify ``payload`` is an openWakeWord-compatible ONNX classifier; return its input frame count."""
    if not payload:
        raise ValueError("Uploaded ONNX file is empty")
    if len(payload) > _MAX_UPLOAD_BYTES:
        raise ValueError(f"Uploaded ONNX file exceeds the {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    try:
        session = ort.InferenceSession(payload, sess_options=options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError(f"Invalid ONNX model: {exc}") from exc
    return _classifier_input_frames(session)


def _classifier_input_frames(session: ort.InferenceSession) -> int:
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or not outputs:
        raise ValueError("Wake word ONNX model must have one input and at least one output")
    shape = inputs[0].shape
    if len(shape) != 3:
        raise ValueError(f"Expected 3D openWakeWord input [batch, frames, {_EMBEDDING_DIM}], got {shape}")
    frames_dim, embed_dim = shape[1], shape[2]
    if isinstance(embed_dim, int) and embed_dim != _EMBEDDING_DIM:
        raise ValueError(f"Expected embedding size {_EMBEDDING_DIM}, got {embed_dim}")
    if not isinstance(frames_dim, int) or frames_dim <= 0 or frames_dim > _FEATURE_MAX_FRAMES:
        raise ValueError(f"Expected positive frame window <= {_FEATURE_MAX_FRAMES}, got {frames_dim!r}")
    return frames_dim


def save_custom_model(custom_dir: Path, filename: str, payload: bytes) -> WakeModelInfo:
    """Validate and atomically store an uploaded custom openWakeWord ``.onnx`` model."""
    raw_name = Path(filename).name
    if not raw_name.lower().endswith(".onnx"):
        raise ValueError("Wake word model file must end with .onnx")
    stem = raw_name[:-5].strip()
    if not _MODEL_NAME_RE.fullmatch(stem):
        raise ValueError("Model name must contain only letters, digits, hyphens, or underscores")
    if stem in BUILTIN_MODELS:
        raise ValueError(f"Cannot overwrite built-in wake word model {stem!r}")

    validate_custom_model_bytes(payload)

    custom_dir.mkdir(parents=True, exist_ok=True)
    target = custom_dir / f"{stem}.onnx"
    temporary = NamedTemporaryFile(dir=custom_dir, prefix=f".{stem}.", suffix=".tmp", delete=False)
    temp_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(payload)
        temp_path.replace(target)
    finally:
        temp_path.unlink(missing_ok=True)
    logger.info("Saved custom wake word model %s to %s", stem, target)
    return WakeModelInfo(id=stem, label=_format_label(stem), source="custom", cached=True)


def delete_custom_model(custom_dir: Path, model_id: str) -> None:
    """Delete a custom ``.onnx`` model from ``custom_dir``."""
    if model_id in BUILTIN_MODELS:
        raise ValueError(f"Built-in wake word model {model_id!r} cannot be deleted")
    if not _MODEL_NAME_RE.fullmatch(model_id):
        raise ValueError(f"Invalid wake word model name {model_id!r}")
    target = custom_dir / f"{model_id}.onnx"
    if not target.is_file():
        raise FileNotFoundError(f"Custom wake word model {model_id!r} does not exist")
    target.unlink()
    logger.info("Deleted custom wake word model %s", model_id)


class OpenWakeWordDetector:
    """Streaming openWakeWord detector running mel, embedding, and wake classifier ONNX models on CPU."""

    SAMPLE_RATE = SAMPLE_RATE
    CHUNK_SAMPLES = CHUNK_SAMPLES

    def __init__(
        self,
        model_id: str,
        *,
        threshold: float = 0.5,
        custom_dir: Path | None = None,
        cache_dir: Path | None = None,
        mel_session: ort.InferenceSession | None = None,
        embedding_session: ort.InferenceSession | None = None,
        classifier_session: ort.InferenceSession | None = None,
    ) -> None:
        """Load the shared feature models and the selected wake word classifier."""
        self.model_id = model_id
        self.threshold = float(threshold)
        self.last_score = 0.0

        resolved_cache = cache_dir or _cache_dir()
        if mel_session is None:
            mel_path = _ensure_release_file(
                "melspectrogram.onnx", _FEATURE_MODELS["melspectrogram.onnx"], resolved_cache
            )
            mel_session = _single_thread_session(mel_path)
        if embedding_session is None:
            emb_path = _ensure_release_file(
                "embedding_model.onnx", _FEATURE_MODELS["embedding_model.onnx"], resolved_cache
            )
            embedding_session = _single_thread_session(emb_path)
        if classifier_session is None:
            classifier_path = resolve_model_path(model_id, custom_dir, cache_dir=resolved_cache)
            classifier_session = _single_thread_session(classifier_path)

        self._mel_session = mel_session
        self._mel_input = mel_session.get_inputs()[0].name
        self._embedding_session = embedding_session
        self._embedding_input = embedding_session.get_inputs()[0].name
        self._classifier_session = classifier_session
        self._classifier_input = classifier_session.get_inputs()[0].name
        self._classifier_frames = _classifier_input_frames(classifier_session)

        # Match openWakeWord's feature-buffer seeding once and reuse the initial embeddings on reset().
        self._initial_features = self._seed_features()
        self.reset()

    def _seed_features(self) -> NDArray[np.float32]:
        rng = np.random.default_rng(0)
        noise = rng.integers(-1000, 1000, size=SAMPLE_RATE * 4, dtype=np.int16)
        mel = self._compute_mel(noise)
        windows = [
            mel[i : i + _MEL_WINDOW_FRAMES]
            for i in range(0, mel.shape[0], 8)
            if mel[i : i + _MEL_WINDOW_FRAMES].shape[0] == _MEL_WINDOW_FRAMES
        ]
        if not windows:
            return np.zeros((self._classifier_frames, _EMBEDDING_DIM), dtype=np.float32)
        batch = np.asarray(windows, dtype=np.float32)[..., None]
        raw = np.asarray(self._embedding_session.run(None, {self._embedding_input: batch})[0], dtype=np.float32)
        return raw.reshape(-1, _EMBEDDING_DIM)

    def _compute_mel(self, samples: NDArray[np.int16]) -> NDArray[np.float32]:
        raw = self._mel_session.run(None, {self._mel_input: samples[None, :].astype(np.float32)})[0]
        spec = np.asarray(raw, dtype=np.float32).reshape(-1, 32)
        # Mandatory openWakeWord mel scaling so ONNX output matches Google's speech_embedding training range.
        return np.asarray(spec / np.float32(10.0) + np.float32(2.0), dtype=np.float32)

    def set_threshold(self, threshold: float) -> None:
        """Update the classifier threshold used for subsequent audio chunks."""
        self.threshold = float(threshold)

    def reset(self) -> None:
        """Reset streaming audio, mel, and embedding buffers."""
        self._pending = np.empty(0, dtype=np.int16)
        self._raw_tail = np.empty(0, dtype=np.int16)
        self._mel_buffer = np.ones((_MEL_WINDOW_FRAMES, 32), dtype=np.float32)
        self._feature_buffer = self._initial_features.copy()
        self._warmup_chunks = 0
        self.last_score = 0.0

    def process(self, audio: NDArray[np.int16], sample_rate: int) -> WakeDetection | None:
        """Process 16 kHz mono PCM audio and return the highest-scoring trigger above threshold."""
        if sample_rate != self.SAMPLE_RATE:
            raise ValueError("openWakeWord requires 16 kHz microphone audio")
        samples = np.asarray(audio, dtype=np.int16).reshape(-1)
        if samples.size == 0:
            return None

        combined = np.concatenate((self._pending, samples)) if self._pending.size else samples
        n_chunks = combined.size // self.CHUNK_SAMPLES
        if n_chunks == 0:
            self._pending = combined.copy()
            return None

        even_samples = n_chunks * self.CHUNK_SAMPLES
        self._pending = combined[even_samples:].copy()

        best: WakeDetection | None = None
        for idx in range(n_chunks):
            chunk = combined[idx * self.CHUNK_SAMPLES : (idx + 1) * self.CHUNK_SAMPLES]
            score = self._step_chunk(chunk)
            if score >= self.threshold and (best is None or score > best.score):
                best = WakeDetection(model=self.model_id, score=score)
        return best

    def _step_chunk(self, chunk: NDArray[np.int16]) -> float:
        # Preserve the 480-sample overlap context needed by openWakeWord's streaming melspectrogram model.
        self._raw_tail = np.concatenate((self._raw_tail, chunk))[-(self.CHUNK_SAMPLES + _MEL_CONTEXT_SAMPLES) :]
        mel = self._compute_mel(self._raw_tail)
        self._mel_buffer = np.vstack((self._mel_buffer, mel))[-_MEL_MAX_FRAMES:]

        mel_window = self._mel_buffer[-_MEL_WINDOW_FRAMES:][None, :, :, None].astype(np.float32)
        embedding = np.asarray(
            self._embedding_session.run(None, {self._embedding_input: mel_window})[0],
            dtype=np.float32,
        ).reshape(1, _EMBEDDING_DIM)
        self._feature_buffer = np.vstack((self._feature_buffer, embedding))[-_FEATURE_MAX_FRAMES:]

        if self._feature_buffer.shape[0] < self._classifier_frames:
            return 0.0
        features = self._feature_buffer[-self._classifier_frames :][None, :, :].astype(np.float32)
        prediction = np.asarray(
            self._classifier_session.run(None, {self._classifier_input: features})[0],
            dtype=np.float32,
        )
        score = float(prediction.reshape(-1)[0])

        self._warmup_chunks += 1
        if self._warmup_chunks <= _WARMUP_CHUNKS:
            score = 0.0
        self.last_score = score
        return score
