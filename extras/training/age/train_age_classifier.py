"""Train a lightweight MFCC-based adult vs child classifier."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .age_features import SAMPLE_RATE, adult_child_feature_pair, load_audio

ADULT_LABEL = 0
CHILD_LABEL = 1


def iter_audio_files(root: Path, max_files_per_label: int | None) -> list[Path]:
    files: list[Path] = []
    for label_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        wavs = sorted(label_dir.rglob("*.wav"))
        if not wavs:
            continue
        if max_files_per_label is not None:
            wavs = wavs[:max_files_per_label]
        files.extend(wavs)
    return files


def build_dataset(file_paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[int] = []

    for path in tqdm(file_paths, desc="Extracting features"):
        waveform = load_audio(path, SAMPLE_RATE)
        adult_vec, child_vec = adult_child_feature_pair(waveform, SAMPLE_RATE)
        features.append(adult_vec)
        labels.append(ADULT_LABEL)
        features.append(child_vec)
        labels.append(CHILD_LABEL)

    X = np.vstack(features)
    y = np.asarray(labels, dtype=np.int64)
    return X, y


def train_classifier(
    data_dir: Path,
    output_path: Path,
    max_files_per_label: int | None,
    seed: int,
) -> None:
    rng = random.Random(seed)
    file_paths = iter_audio_files(data_dir, max_files_per_label)
    if not file_paths:
        raise RuntimeError(f"No wav files found under {data_dir}")
    rng.shuffle(file_paths)

    X, y = build_dataset(file_paths)
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    clf = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        solver="lbfgs",
    )
    clf.fit(X_train_scaled, y_train)

    y_pred = clf.predict(X_val_scaled)
    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred)
    print(f"Validation accuracy: {acc:.4f} | F1 (child class=1): {f1:.4f}")
    print(
        classification_report(
            y_val,
            y_pred,
            target_names=["adult", "child"],
            digits=4,
        ),
    )
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_val, y_pred))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "model": clf}, output_path)
    print(f"Saved age classifier to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MFCC-based adult vs child classifier.")
    default_data = Path(
        Path(__file__).resolve().parent.parent / "data" / "IndicAccentDB"
    )
    default_output = Path(Path(__file__).resolve().parent.parent.parent / "models" / "age_classifier.joblib")
    parser.add_argument("--data_dir", type=Path, default=default_data)
    parser.add_argument("--output_path", type=Path, default=default_output)
    parser.add_argument("--max_files_per_label", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_classifier(
        data_dir=args.data_dir,
        output_path=args.output_path,
        max_files_per_label=args.max_files_per_label,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
