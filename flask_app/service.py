"""Shared inference utilities for the Flask backend."""
from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, HubertModel

from extras.training.accent.model import BiLSTMClassifier
from extras.training.age.age_features import extract_feature_vector, SAMPLE_RATE as AGE_SAMPLE_RATE

SAMPLE_RATE = 16_000
HUBERT_NAME = "facebook/hubert-large-ls960-ft"
ACCENT_MODEL_PATH = Path("models/accent_bilstm_hubert.pth")
AGE_MODEL_PATH = Path("models/age_classifier.joblib")

ACCENT_TO_CUISINE: Dict[str, str] = {
    "andhrapradesh": "Pulihora",
    "gujrat": "Undhiyu",
    "jharkhand": "Thekua",
    "karnataka": "Mysore Pak",
    "kerala": "Kerala Sadya",
    "tamil": "Dosa",
}
DEFAULT_CUISINE = "Masala Chai"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_feature_extractor: Optional[AutoFeatureExtractor] = None
_hubert: Optional[HubertModel] = None
_accent_model: Optional[BiLSTMClassifier] = None
_age_bundle: Optional[dict] = None
_idx2label: Optional[Dict[int, str]] = None


def _ensure_accent_models_loaded() -> None:
    global _feature_extractor, _hubert, _accent_model, _idx2label
    if _feature_extractor is not None and _hubert is not None and _accent_model is not None:
        return
    if not ACCENT_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Accent model not found at {ACCENT_MODEL_PATH}. Download it before starting the server.",
        )
    checkpoint = torch.load(ACCENT_MODEL_PATH, map_location="cpu")
    _idx2label = checkpoint["idx2label"]

    _feature_extractor = AutoFeatureExtractor.from_pretrained(HUBERT_NAME)
    _feature_extractor.sampling_rate = SAMPLE_RATE

    _hubert = HubertModel.from_pretrained(HUBERT_NAME)
    _hubert.to(DEVICE)
    _hubert.eval()
    _hubert.requires_grad_(False)

    _accent_model = BiLSTMClassifier(
        input_dim=checkpoint["config"]["input_dim"],
        hidden_dim=checkpoint["config"]["hidden_dim"],
        num_layers=checkpoint["config"]["num_layers"],
        num_classes=len(checkpoint["label2idx"]),
    )
    _accent_model.load_state_dict(checkpoint["model_state"])
    _accent_model.to(DEVICE)
    _accent_model.eval()


def _ensure_age_model_loaded() -> None:
    global _age_bundle
    if _age_bundle is not None:
        return
    if AGE_MODEL_PATH.exists():
        _age_bundle = joblib.load(AGE_MODEL_PATH)


def _load_waveform(audio_bytes: bytes) -> np.ndarray:
    with io.BytesIO(audio_bytes) as buffer:
        waveform, _ = librosa.load(buffer, sr=SAMPLE_RATE, mono=True)
    return waveform.astype(np.float32)


def _normalize_label(label: str) -> str:
    return label.replace("_", "").replace(" ", "").lower()


def predict_accent(waveform: np.ndarray) -> Tuple[str, float]:
    _ensure_accent_models_loaded()
    assert _feature_extractor and _hubert and _accent_model and _idx2label

    features = _feature_extractor(
        [waveform],
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    input_values = features.input_values.to(DEVICE)
    attention_mask = features.attention_mask.to(DEVICE)

    with torch.no_grad():
        hubert_outputs = _hubert(input_values=input_values, attention_mask=attention_mask)
        embeddings = hubert_outputs.last_hidden_state
        lengths = attention_mask.sum(dim=1).cpu()
        logits = _accent_model(embeddings, lengths)
        probs = torch.softmax(logits, dim=1)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        confidence = float(probs[0, pred_idx].item())

    label = _idx2label[pred_idx]
    return label, confidence


def predict_age_group(waveform: np.ndarray) -> Optional[Tuple[str, float]]:
    _ensure_age_model_loaded()
    if _age_bundle is None:
        return None
    scaler = _age_bundle["scaler"]
    model = _age_bundle["model"]
    feature_vec = extract_feature_vector(waveform, sample_rate=AGE_SAMPLE_RATE)
    feats = scaler.transform(feature_vec.reshape(1, -1))
    probs = model.predict_proba(feats)[0]
    idx = int(np.argmax(probs))
    label = "adult" if idx == 0 else "child"
    confidence = float(probs[idx])
    return label, confidence


def run_inference(audio_bytes: bytes) -> Dict[str, object]:
    waveform = _load_waveform(audio_bytes)
    accent_label, accent_conf = predict_accent(waveform)
    cuisine = ACCENT_TO_CUISINE.get(_normalize_label(accent_label), DEFAULT_CUISINE)

    age_result = predict_age_group(waveform)
    if age_result is not None:
        age_label, age_conf = age_result
    else:
        age_label, age_conf = None, None

    return {
        "accent": accent_label,
        "accent_confidence": accent_conf,
        "cuisine": cuisine,
        "age_group": age_label,
        "age_confidence": age_conf,
    }
