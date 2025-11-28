"""Quick audit of IndicAccentDB dataset structure."""
import os
from pathlib import Path

DATA_DIR = "IndicAccentDB"

print("=" * 60)
print("DATASET AUDIT: IndicAccentDB")
print("=" * 60)

total_files = 0
folder_stats = []

for folder in sorted(os.listdir(DATA_DIR)):
    folder_path = Path(DATA_DIR) / folder
    if not folder_path.is_dir():
        continue
    
    wav_files = list(folder_path.glob("*.wav"))
    wav_count = len(wav_files)
    total_files += wav_count
    
    # Get sample files and sizes
    samples = []
    for i, wav_file in enumerate(wav_files[:3]):  # First 3 samples
        size_mb = wav_file.stat().st_size / (1024 * 1024)
        samples.append(f"  {wav_file.name} ({size_mb:.2f} MB)")
    
    folder_stats.append({
        "folder": folder,
        "count": wav_count,
        "samples": samples
    })
    
    print(f"\n📁 {folder}: {wav_count} files")
    if samples:
        print("\n".join(samples))

print("\n" + "=" * 60)
print(f"TOTAL: {total_files} .wav files across {len(folder_stats)} folders")
print("=" * 60)

# Check for balance
if folder_stats:
    counts = [s["count"] for s in folder_stats]
    min_count = min(counts)
    max_count = max(counts)
    avg_count = sum(counts) / len(counts)
    
    print(f"\n📊 Balance: Min={min_count}, Max={max_count}, Avg={avg_count:.1f}")
    
    if max_count > 2 * min_count:
        print("⚠️  WARNING: Dataset is imbalanced (>2x difference)")
    else:
        print("✅ Dataset is reasonably balanced")
