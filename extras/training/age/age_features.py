"""Utilities for extracting MFCC + prosodic features for age classification."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import librosa
import numpy as np

SAMPLE_RATE = 16_000
N_MFCC = 40
PITCH_SHIFT_SEMITONES = 4.0  # used to synthesize child-like samples


def load_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Load an audio file as mono float32 waveform."""
    waveform, _ = librosa.load(path.as_posix(), sr=sample_rate, mono=True)
    return waveform.astype(np.float32)


def pitch_shift_waveform(waveform: np.ndarray, sample_rate: int, semitones: float) -> np.ndarray:
    """Return a pitch-shifted copy of the waveform."""
    return librosa.effects.pitch_shift(waveform, sr=sample_rate, n_steps=semitones)


def _mfcc_stats(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=waveform, sr=sample_rate, n_mfcc=N_MFCC)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])


def _prosodic_stats(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    features = []

    # Duration (seconds)
    duration = len(waveform) / sample_rate
    features.append(duration)

    # Energy via RMS
    rms = librosa.feature.rms(y=waveform)
    features.extend([rms.mean(), rms.std()])

    # Spectral centroid
    centroid = librosa.feature.spectral_centroid(y=waveform, sr=sample_rate)
    features.extend([centroid.mean(), centroid.std()])

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(y=waveform)
    features.extend([zcr.mean(), zcr.std()])

    # Pitch statistics via PYIN (robust against unvoiced regions)
    try:
        f0, _, _ = librosa.pyin(
            waveform,
            fmin=librosa.note_to_hz("C3"),
            fmax=librosa.note_to_hz("C7"),
            sr=sample_rate,
        )
        f0_clean = f0[~np.isnan(f0)]
        if f0_clean.size:
            features.extend(
                [
                    float(np.median(f0_clean)),
                    float(np.mean(f0_clean)),
                    float(np.std(f0_clean)),
                    float(np.max(f0_clean) - np.min(f0_clean)),
                ],
            )
        else:
            features.extend([0.0, 0.0, 0.0, 0.0])
    except Exception:
        features.extend([0.0, 0.0, 0.0, 0.0])

    return np.array(features, dtype=np.float32)


def extract_feature_vector(waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Return concatenated MFCC + prosodic stats."""
    mfcc_vec = _mfcc_stats(waveform, sample_rate)
    prosodic_vec = _prosodic_stats(waveform, sample_rate)
    return np.concatenate([mfcc_vec, prosodic_vec]).astype(np.float32)


def adult_child_feature_pair(waveform: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Tuple[np.ndarray, np.ndarray]:
    """Return feature vectors for (adult_waveform, synthetic_child_waveform)."""
    adult_vec = extract_feature_vector(waveform, sample_rate)
    child_wave = pitch_shift_waveform(waveform, sample_rate, PITCH_SHIFT_SEMITONES)
    child_vec = extract_feature_vector(child_wave, sample_rate)
    return adult_vec, child_vec
