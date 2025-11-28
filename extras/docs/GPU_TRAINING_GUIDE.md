# GPU Training Guide

## System Information
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU
- **PyTorch**: 2.6.0+cu124 (CUDA 12.4)
- **Status**: ✓ GPU training enabled

## Training Commands

### Basic GPU Training
```bash
python -m training.accent.train --device cuda
```

### GPU Training with Mixed Precision (Faster & Less Memory)
```bash
python -m training.accent.train --device cuda --use_amp
```

### Full Training Example
```bash
python -m training.accent.train \
  --device cuda \
  --use_amp \
  --data_dir training/data/IndicAccentDB \
  --epochs 20 \
  --batch_size 16 \
  --hidden_dim 256 \
  --num_layers 2 \
  --learning_rate 0.001
```

## Performance Tips

1. **Use Mixed Precision (--use_amp)**: Speeds up training by ~2x and reduces memory usage
2. **Increase Batch Size**: With GPU, you can typically use larger batch sizes (try 16 or 32)
3. **Adjust num_workers**: Set to 4-8 for faster data loading on GPU systems

## Verify GPU Usage

Run the test script to verify GPU is working:
```bash
python -m training.accent.test_gpu
```

During training, you should see:
- `Using device: cuda:0 (NVIDIA GeForce RTX 3050 Laptop GPU)`
- `Mixed precision training (AMP) enabled.` (if using --use_amp)
- `Model device: cuda:0`
- `HuBERT device: cuda:0`

## Troubleshooting

If GPU is not being used:
1. Check CUDA availability: `python -c "import torch; print(torch.cuda.is_available())"`
2. Verify PyTorch version: `python -c "import torch; print(torch.__version__)"`
3. Should show: `2.6.0+cu124` (not `cpu`)

If you see `cpu` version:
```bash
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

## Expected Performance

With GPU acceleration:
- **Training speed**: ~5-10x faster than CPU
- **Mixed precision**: Additional ~2x speedup
- **Batch size**: Can increase 2-4x compared to CPU

## MFCC Age Classifier (Adult vs Child)

1. Generate synthetic child samples on the fly and train the lightweight classifier:
  ```bash
  python -m training.age.train_age_classifier --data_dir training/data/IndicAccentDB --output_path models/age_classifier.joblib --max_files_per_label 200
  ```
  - Original clips are treated as **adult**.
  - A pitch-shift of +4 semitones produces synthetic **child** counterparts.
  - Features: MFCC mean/std + prosodic stats (duration, energy, spectral centroid, pitch).

2. The script prints validation accuracy/F1 and saves `age_classifier.joblib` (scaler + logistic regression).

3. Place `age_classifier.joblib` in `models/`. When present, the Flask API (and React client) returns both **Accent** and **Age group** predictions along with confidence scores.
