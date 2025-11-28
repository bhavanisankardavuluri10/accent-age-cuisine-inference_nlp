import argparse
import os
import random
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("TRANSFORMERS_NO_TORCHVISION", "1")

import librosa
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm
from transformers import AutoFeatureExtractor, HubertModel

from .model import BiLSTMClassifier


def _find_project_root(marker: str = "models") -> Path:
    path = Path(__file__).resolve()
    for parent in [path] + list(path.parents):
        if (parent / marker).exists():
            return parent
    return Path(__file__).resolve().parent


PROJECT_ROOT = _find_project_root()
DEFAULT_DATA_DIR = PROJECT_ROOT / "extras" / "training" / "data" / "IndicAccentDB"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "accent_bilstm_hubert.pth"


class AccentDataset(Dataset):
    """Dataset that loads waveforms and labels from a folder structure."""

    def __init__(
        self,
        root_dir: str,
        sample_rate: int = 16_000,
        max_files_per_label: int | None = None,
        seed: int = 42,
    ) -> None:
        self.root_dir = root_dir
        self.sample_rate = sample_rate
        self.filepaths: List[str] = []
        self.labels: List[str] = []
        rng = random.Random(seed)

        for label_name in sorted(os.listdir(root_dir)):
            label_path = os.path.join(root_dir, label_name)
            if not os.path.isdir(label_path):
                continue
            wav_files = [
                os.path.join(label_path, fname)
                for fname in os.listdir(label_path)
                if fname.lower().endswith(".wav")
            ]
            if not wav_files:
                continue
            rng.shuffle(wav_files)
            if max_files_per_label is not None:
                wav_files = wav_files[:max_files_per_label]
            self.filepaths.extend(wav_files)
            self.labels.extend([label_name] * len(wav_files))

        if not self.filepaths:
            raise RuntimeError(f"No .wav files found under {root_dir}.")

        unique_labels = sorted(set(self.labels))
        self.label2idx = {label: idx for idx, label in enumerate(unique_labels)}
        self.idx2label = {idx: label for label, idx in self.label2idx.items()}

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        filepath = self.filepaths[index]
        label = self.labels[index]
        waveform, _ = librosa.load(filepath, sr=self.sample_rate, mono=True)
        waveform = torch.from_numpy(waveform.astype(np.float32))
        label_idx = self.label2idx[label]
        return waveform, label_idx


def collate_waveforms(batch: List[Tuple[torch.Tensor, int]]) -> Tuple[List[np.ndarray], torch.Tensor]:
    waveforms, labels = zip(*batch)
    waveform_list = [waveform.numpy() for waveform in waveforms]
    label_tensor = torch.tensor(labels, dtype=torch.long)
    return waveform_list, label_tensor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: BiLSTMClassifier,
    feature_extractor: AutoFeatureExtractor,
    hubert: HubertModel,
    dataloader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []
    scaler = torch.amp.GradScaler('cuda') if use_amp else None

    progress = tqdm(dataloader, desc="Training", leave=False)
    for waveforms, targets in progress:
        features = feature_extractor(
            waveforms,
            sampling_rate=feature_extractor.sampling_rate or 16_000,
            return_tensors="pt",
            padding=True,
        )
        input_values = features.input_values.to(device)
        attention_mask = features.attention_mask.to(device)
        targets = targets.to(device)

        # Use mixed precision for HuBERT forward pass if enabled
        with torch.no_grad():
            if use_amp:
                with torch.amp.autocast('cuda'):
                    hubert_outputs = hubert(
                        input_values=input_values,
                        attention_mask=attention_mask,
                    )
            else:
                hubert_outputs = hubert(
                    input_values=input_values,
                    attention_mask=attention_mask,
                )
        embeddings = hubert_outputs.last_hidden_state.detach()
        lengths = attention_mask.sum(dim=1).cpu()

        # Forward pass through classifier with mixed precision
        if use_amp:
            with torch.amp.autocast('cuda'):
                logits = model(embeddings, lengths)
                loss = criterion(logits, targets)
        else:
            logits = model(embeddings, lengths)
            loss = criterion(logits, targets)

        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())
        total_loss += loss.item() * targets.size(0)

        progress.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(dataloader.dataset)
    accuracy = accuracy_score(all_targets, all_preds)
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(
    model: BiLSTMClassifier,
    feature_extractor: AutoFeatureExtractor,
    hubert: HubertModel,
    dataloader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []

    progress = tqdm(dataloader, desc="Validation", leave=False)
    for waveforms, targets in progress:
        features = feature_extractor(
            waveforms,
            sampling_rate=feature_extractor.sampling_rate or 16_000,
            return_tensors="pt",
            padding=True,
        )
        input_values = features.input_values.to(device)
        attention_mask = features.attention_mask.to(device)
        targets = targets.to(device)

        # Use mixed precision for inference if enabled
        if use_amp:
            with torch.amp.autocast('cuda'):
                hubert_outputs = hubert(
                    input_values=input_values,
                    attention_mask=attention_mask,
                )
                embeddings = hubert_outputs.last_hidden_state
                lengths = attention_mask.sum(dim=1).cpu()
                logits = model(embeddings, lengths)
                loss = criterion(logits, targets)
        else:
            hubert_outputs = hubert(
                input_values=input_values,
                attention_mask=attention_mask,
            )
            embeddings = hubert_outputs.last_hidden_state
            lengths = attention_mask.sum(dim=1).cpu()
            logits = model(embeddings, lengths)
            loss = criterion(logits, targets)

        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(targets.cpu().tolist())
        total_loss += loss.item() * targets.size(0)

        progress.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(dataloader.dataset)
    accuracy = accuracy_score(all_targets, all_preds)
    return avg_loss, accuracy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a HuBERT + BiLSTM accent classifier.")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help="Root directory containing accent subfolders.",
    )
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=8, help="Mini-batch size.")
    parser.add_argument("--hidden_dim", type=int, default=256, help="BiLSTM hidden dimension.")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of LSTM layers.")
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-3,
        help="Optimizer learning rate.",
    )
    parser.add_argument(
        "--max_files_per_label",
        type=int,
        default=None,
        help="Optional cap on number of audio files per label.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to save the trained model.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help="DataLoader worker processes.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use: 'cpu', 'cuda' or None to auto-detect (default: None).",
    )
    parser.add_argument(
        "--use_amp",
        action="store_true",
        help="Use automatic mixed precision (AMP) for faster training on GPU.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Resolve device: allow explicit override via --device
    if args.device:
        device_str = args.device
    else:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    device_name = None
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            device_name = torch.cuda.get_device_name(device.index or 0)
        except Exception:
            device_name = f"cuda:{device.index or 0}"
    print(f"Using device: {device} {f'({device_name})' if device_name else ''}")
    
    # Check if AMP is requested but device is CPU
    use_amp = args.use_amp and device.type == "cuda"
    if args.use_amp and device.type == "cpu":
        print("Warning: --use_amp was requested but device is CPU. Disabling AMP.")
    if use_amp:
        print("Mixed precision training (AMP) enabled.")

    dataset = AccentDataset(
        root_dir=args.data_dir,
        sample_rate=16_000,
        max_files_per_label=args.max_files_per_label,
        seed=args.seed,
    )
    print(
        f"Loaded {len(dataset)} files across {len(dataset.label2idx)} accents: "
        + ", ".join(sorted(dataset.label2idx.keys())),
    )

    indices = list(range(len(dataset)))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=args.seed,
        stratify=[dataset.labels[i] for i in indices],
    )

    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_waveforms,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_waveforms,
    )

    feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/hubert-large-ls960-ft")
    if feature_extractor.sampling_rate != 16_000:
        print(
            f"Feature extractor sampling rate {feature_extractor.sampling_rate} != 16000, overriding.",
        )
        feature_extractor.sampling_rate = 16_000

    hubert_model = HubertModel.from_pretrained("facebook/hubert-large-ls960-ft")
    # Move hubert to the chosen device and disable gradients
    hubert_model = hubert_model.to(device)
    hubert_model.eval()
    hubert_model.requires_grad_(False)

    num_classes = len(dataset.label2idx)
    model = BiLSTMClassifier(
        input_dim=hubert_model.config.hidden_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_classes=num_classes,
    ).to(device)

    # Compute class weights to handle imbalance
    from collections import Counter
    label_counts = Counter(dataset.labels)
    total_samples = len(dataset.labels)
    class_weights = torch.tensor(
        [total_samples / (num_classes * label_counts[dataset.idx2label[i]]) 
         for i in range(num_classes)],
        dtype=torch.float32,
    ).to(device)
    print(f"Class weights: {dict(zip(dataset.label2idx.keys(), class_weights.cpu().tolist()))}")

    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    # Verify model and tensors are on the correct device
    print(f"Model device: {next(model.parameters()).device}")
    print(f"HuBERT device: {next(hubert_model.parameters()).device}")
    print(f"Class weights device: {class_weights.device}")

    best_val_accuracy = 0.0

    for epoch in range(args.epochs):
        print(f"Epoch {epoch + 1}/{args.epochs}")
        train_loss, train_acc = train_one_epoch(
            model,
            feature_extractor,
            hubert_model,
            train_loader,
            criterion,
            optimizer,
            device,
            use_amp=use_amp,
        )
        val_loss, val_acc = evaluate(
            model,
            feature_extractor,
            hubert_model,
            val_loader,
            criterion,
            device,
            use_amp=use_amp,
        )
        print(
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}",
        )
        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "label2idx": dataset.label2idx,
                    "idx2label": dataset.idx2label,
                    "config": {
                        "input_dim": hubert_model.config.hidden_size,
                        "hidden_dim": args.hidden_dim,
                        "num_layers": args.num_layers,
                    },
                },
                "accent_bilstm_hubert.pth",
            )
            print(f"Saved improved model to {args.output_path}")

    print(f"Best validation accuracy: {best_val_accuracy:.4f}")


if __name__ == "__main__":
    main()

