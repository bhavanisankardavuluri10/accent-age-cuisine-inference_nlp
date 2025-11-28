import argparse
from pathlib import Path

import librosa
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoFeatureExtractor, HubertModel

from .model import BiLSTMClassifier


def _find_project_root(marker: str = "models") -> Path:
    """Return repository root by walking upwards until marker folder exists."""
    path = Path(__file__).resolve()
    for parent in [path] + list(path.parents):
        if (parent / marker).exists():
            return parent
    return Path(__file__).resolve().parent


PROJECT_ROOT = _find_project_root()
DEFAULT_DATA_DIR = PROJECT_ROOT / "extras" / "training" / "data" / "IndicAccentDB"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "accent_bilstm_hubert.pth"

def load_models(model_path: Path, hubert_name: str, sample_rate: int, device: torch.device):
    checkpoint = torch.load(model_path, map_location="cpu")
    label2idx = checkpoint["label2idx"]
    idx2label = checkpoint["idx2label"]

    model = BiLSTMClassifier(
        input_dim=checkpoint["config"]["input_dim"],
        hidden_dim=checkpoint["config"]["hidden_dim"],
        num_layers=checkpoint["config"]["num_layers"],
        num_classes=len(label2idx),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    fe = AutoFeatureExtractor.from_pretrained(hubert_name)
    fe.sampling_rate = sample_rate

    hubert = HubertModel.from_pretrained(hubert_name)
    hubert.to(device).eval()

    return model, fe, hubert, label2idx, idx2label

@torch.no_grad()
def predict_file(wav_path: Path, model, fe, hubert, device, sample_rate: int) -> int:
    # Load audio
    waveform, _ = librosa.load(str(wav_path), sr=sample_rate, mono=True)
    features = fe([waveform.astype(np.float32)], sampling_rate=sample_rate, return_tensors="pt", padding=True)
    input_values = features.input_values.to(device)
    attention_mask = features.attention_mask.to(device)

    outputs = hubert(input_values=input_values, attention_mask=attention_mask)
    embeddings = outputs.last_hidden_state
    lengths = attention_mask.sum(dim=1).cpu()
    logits = model(embeddings, lengths)
    pred_idx = int(torch.argmax(logits, dim=1).item())
    return pred_idx

def collect_files(data_dir: Path, max_files_per_label: int | None):
    items = []
    for label_dir in sorted([p for p in data_dir.iterdir() if p.is_dir()]):
        label_name = label_dir.name
        wavs = sorted([p for p in label_dir.rglob("*.wav")])
        if max_files_per_label is not None:
            wavs = wavs[:max_files_per_label]
        for w in wavs:
            items.append((w, label_name))
    return items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR, help="Root with subfolders per label")
    ap.add_argument("--model_path", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--hubert_name", type=str, default="facebook/hubert-large-ls960-ft")
    ap.add_argument("--sample_rate", type=int, default=16_000)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_files_per_label", type=int, default=None)
    args = ap.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"Using device: {device}")

    model, fe, hubert, label2idx, idx2label = load_models(args.model_path, args.hubert_name, args.sample_rate, device)

    # Build a consistent mapping from string labels to indices using training mapping.
    # Normalize folder names to match training labels (lower, remove spaces/underscores).
    def norm(s: str) -> str:
        return s.replace("_", "").replace(" ", "").lower()

    train_labels_norm = {norm(k): v for k, v in label2idx.items()}

    items = collect_files(args.data_dir, args.max_files_per_label)
    if not items:
        print("No WAV files found.")
        return

    y_true_idx, y_pred_idx = [], []
    missing = set()

    for wav_path, raw_label in tqdm(items, desc="Evaluating"):
        nl = norm(raw_label)
        if nl not in train_labels_norm:
            missing.add(raw_label)
            continue
        true_idx = train_labels_norm[nl]
        pred_idx = predict_file(wav_path, model, fe, hubert, device, args.sample_rate)
        y_true_idx.append(true_idx)
        y_pred_idx.append(pred_idx)

    if missing:
        print("Warning: These folder labels were not in training labels and were skipped:", sorted(missing))

    if not y_true_idx:
        print("No comparable samples after label filtering.")
        return

    acc = accuracy_score(y_true_idx, y_pred_idx)
    print(f"\nAccuracy: {acc:.4f}")

    # Prepare nice names in report order
    num_classes = len(idx2label)
    target_names = [idx2label[i] for i in range(num_classes)]

    print("\nClassification report:")
    print(classification_report(y_true_idx, y_pred_idx, labels=list(range(num_classes)), target_names=target_names, digits=4))

    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_true_idx, y_pred_idx, labels=list(range(num_classes))))

if __name__ == "__main__":
    main()