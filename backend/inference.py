"""ONNX preprocessing and inference module for SmartBin Vision."""

from __future__ import annotations

import io
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol, Sequence, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - onnxruntime is installed in project venv
    ort = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "smartbin_mobilenetv2.onnx"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "smartbin_mobilenetv2_metadata.json"

CLASSES: list[str] = ["cardboard", "metal", "paper", "plastic"]
INPUT_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
ONNX_INPUT_NAME = "input"
ONNX_OUTPUT_NAME = "logits"


class InvalidImageError(ValueError):
    """Raised when uploaded bytes cannot be decoded as a valid image."""


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before an ONNX model is available."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured classification output from a classifier."""

    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    inference_ms: float


class ClassifierProtocol(Protocol):
    """Dependency-injectable classifier interface used by FastAPI endpoints."""

    model_loaded: bool
    model_version: str
    classes: list[str]

    def predict(self, image_bytes: bytes) -> PredictionResult:
        """Run preprocessing and classification on raw image bytes."""


def validate_and_load_image(image_bytes: bytes) -> Image.Image:
    """Decode and validate raw image bytes as an RGB PIL Image."""
    if not image_bytes:
        raise InvalidImageError("Empty image payload.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.load()
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
        return rgb_img
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise InvalidImageError("Invalid or corrupt image file.") from exc


def preprocess_image(
    image_bytes: bytes,
    input_size: tuple[int, int] = INPUT_SIZE,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert raw image bytes into a normalized NCHW float32 tensor [1, 3, 224, 224]."""
    rgb_img = validate_and_load_image(image_bytes)
    resized = rgb_img.resize(input_size, Image.Resampling.BILINEAR)

    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (arr - mean_arr) / std_arr

    chw = np.transpose(normalized, (2, 0, 1))
    return np.ascontiguousarray(np.expand_dims(chw, axis=0), dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities from 1D or [1, C] logits."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[0]
    elif arr.ndim != 1:
        arr = arr.reshape(-1)
    shifted = arr - np.max(arr)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _normalize_input_size(raw_size: Any) -> tuple[int, int]:
    if isinstance(raw_size, int) and raw_size > 0:
        return (raw_size, raw_size)
    if isinstance(raw_size, (list, tuple)) and len(raw_size) == 2:
        return (int(raw_size[0]), int(raw_size[1]))
    return INPUT_SIZE


class SmartBinClassifier:
    """ONNXRuntime classifier implementing the SmartBin Vision shared contract."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        metadata_path: Optional[Union[str, Path]] = None,
        session: Optional[Any] = None,
        logits_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        self.model_path = self._resolve_path(
            model_path, "SMARTBIN_MODEL_PATH", DEFAULT_MODEL_PATH
        )
        self.metadata_path = self._resolve_path(
            metadata_path, "SMARTBIN_METADATA_PATH", DEFAULT_METADATA_PATH
        )

        self.classes: list[str] = list(CLASSES)
        self.input_size: tuple[int, int] = INPUT_SIZE
        self.mean: tuple[float, float, float] = IMAGENET_MEAN
        self.std: tuple[float, float, float] = IMAGENET_STD
        self.input_name: str = ONNX_INPUT_NAME
        self.output_name: str = ONNX_OUTPUT_NAME
        self.metadata: dict[str, Any] = {}
        self.model_version: str = "unloaded"

        self._session = session
        self._logits_fn = logits_fn

        self._load_metadata()
        self._load_session_if_available()

    @staticmethod
    def _resolve_path(
        explicit: Optional[Union[str, Path]], env_var: str, default: Path
    ) -> Path:
        if explicit is not None:
            return Path(explicit)
        env_val = os.environ.get(env_var, "").strip()
        return Path(env_val) if env_val else default

    def _load_metadata(self) -> None:
        if not self.metadata_path.is_file():
            return
        with self.metadata_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return
        self.metadata = data
        if isinstance(data.get("classes"), list) and len(data["classes"]) == len(CLASSES):
            self.classes = [str(c) for c in data["classes"]]
        if "input_size" in data:
            self.input_size = _normalize_input_size(data["input_size"])
        if isinstance(data.get("mean"), list) and len(data["mean"]) == 3:
            self.mean = (float(data["mean"][0]), float(data["mean"][1]), float(data["mean"][2]))
        if isinstance(data.get("std"), list) and len(data["std"]) == 3:
            self.std = (float(data["std"][0]), float(data["std"][1]), float(data["std"][2]))
        version = data.get("model_version") or data.get("version") or data.get("model_name")
        if version:
            self.model_version = str(version)

    def _load_session_if_available(self) -> None:
        if self._logits_fn is not None:
            if self.model_version == "unloaded":
                self.model_version = "injected-logits-fn"
            return

        if self._session is None and self.model_path.is_file():
            if ort is None:
                raise RuntimeError("onnxruntime is required to load ONNX models.")
            self._session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )

        if self._session is not None and self.model_version == "unloaded":
            self.model_version = self.model_path.stem

    @property
    def model_loaded(self) -> bool:
        """Whether an ONNX session or injected inference callable is active."""
        return self._session is not None or self._logits_fn is not None

    def _run_logits(self, tensor: np.ndarray) -> np.ndarray:
        if self._logits_fn is not None:
            return np.asarray(self._logits_fn(tensor), dtype=np.float32)
        if self._session is None:
            raise ModelNotLoadedError(
                f"ONNX model not found at {self.model_path}. "
                "Place smartbin_mobilenetv2.onnx in models/ or inject a classifier."
            )
        outputs = self._session.run([self.output_name], {self.input_name: tensor})
        return np.asarray(outputs[0], dtype=np.float32)

    def predict(self, image_bytes: bytes) -> PredictionResult:
        """Validate, preprocess, run ONNX forward pass, and return softmax prediction."""
        tensor = preprocess_image(
            image_bytes,
            input_size=self.input_size,
            mean=self.mean,
            std=self.std,
        )
        if not self.model_loaded:
            raise ModelNotLoadedError(
                f"ONNX model not found at {self.model_path}."
            )

        start = time.perf_counter()
        logits = self._run_logits(tensor)
        inference_ms = (time.perf_counter() - start) * 1000.0

        probs = softmax(logits)
        if len(probs) != len(self.classes):
            raise RuntimeError(
                f"Expected {len(self.classes)} output logits, got {len(probs)}."
            )

        top_idx = int(np.argmax(probs))
        prob_dict = {
            label: round(float(probs[idx]), 6)
            for idx, label in enumerate(self.classes)
        }
        return PredictionResult(
            predicted_class=self.classes[top_idx],
            confidence=round(float(probs[top_idx]), 6),
            probabilities=prob_dict,
            inference_ms=round(float(inference_ms), 4),
        )
