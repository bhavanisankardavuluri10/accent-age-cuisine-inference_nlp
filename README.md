# Indian Accent & Age-Aware Cuisine Recommender

A HuBERT-large + BiLSTM pipeline recognizes six Indian state accents and recommends a signature cuisine. A lightweight MFCC + prosodic classifier estimates whether the speaker sounds like an adult or a child. Inference is served through a Flask API with a React front-end.

## Repository Layout

```
.
├── app.py                 # Flask entry point (serves /health and /api/predict)
├── flask_app/
│   └── service.py         # Shared inference utilities
├── extras/
│   ├── training/
│   │   ├── accent/        # HuBERT + BiLSTM training/eval scripts (optional)
│   │   ├── age/           # MFCC feature extraction + age classifier trainer
│   │   └── data/IndicAccentDB # (local) dataset folder: one subdir per accent
│   ├── testing/metrics/   # Dataset audit + evaluation helpers
│   └── docs/              # GPU guide + extended documentation
├── models/                # Downloaded checkpoints (.pth, .joblib)
├── react_app/             # Vite + React client
├── requirements.txt       # Python dependencies (Flask + training stack)
├── react_app/package.json # Node dependencies
└── .gitignore             # Ignores .venv, node_modules, large weights
```

## 1. Environment Setup

> Python ≥ 3.10, Node ≥ 18.

```powershell
# Python
python -m venv .venv
.\.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt

# Node (front-end)
cd react_app
npm install
cd ..
```

## 2. Download Model & Dataset Artifacts

- **Model weights** (accent + age):<br>
  <https://drive.google.com/drive/folders/1abSQ2qsh9jUMDh8ZLAbT2TksLCQVOXwl?usp=sharing>
- **IndicAccentDB subset** (six-state speech dataset):<br>
  <https://drive.google.com/drive/folders/108bMRsOJgZNLcXi4XFnJBizYzlJQd9N0?usp=sharing>

Place the downloaded files in `models/` and `extras/training/data/IndicAccentDB` respectively:

```
models/
├── accent_bilstm_hubert.pth   (~1 GB)
└── age_classifier.joblib      (<10 MB)
```

```
extras/training/data/IndicAccentDB/
├── andhra_pradesh/
├── tamil/
└── … (one subfolder per accent)
```

## 3. Run the Application

1. **Start the Flask API** (serves `http://localhost:8000`).

  ```powershell
  .\.venv\Scripts\activate
  python app.py
  ```

2. **Start the React client** (Vite dev server on `http://localhost:5173`).

  ```powershell
  cd react_app
  npm run dev
  ```

  The Vite dev proxy forwards `/api/*` requests to the Flask server. Keep both terminals running for a full-stack demo.

## 4. Training (optional)

### Accent model (HuBERT + BiLSTM)

```powershell
python -m extras.training.accent.train ^
  --device cuda ^
  --use_amp ^
  --data_dir extras/training/data/IndicAccentDB ^
  --epochs 10 ^
  --batch_size 8
```

### MFCC age classifier

```powershell
python -m extras.training.age.train_age_classifier ^
  --data_dir extras/training/data/IndicAccentDB ^
  --output_path models/age_classifier.joblib ^
  --max_files_per_label 50
```

## 5. Evaluation

```powershell
python -m extras.training.accent.eval ^
  --data_dir extras/training/data/IndicAccentDB ^
  --device cuda
```

Outputs accuracy, macro F1, per-class metrics, and confusion matrix.

## 6. Flask API

```powershell
.\.venv\Scripts\activate
set FLASK_ENV=production
python app.py
# or: flask --app app run --port 8000
```

- `GET /health` → `{status, device}`
- `POST /api/predict` (multipart/form-data, `audio` field) → `{accent, accent_confidence, cuisine, age_group, age_confidence, device}`

## 7. React Front-End

```powershell
cd react_app
npm run dev     # launches Vite dev server on http://localhost:5173
```

The dev server proxies `/api/*` calls to `http://localhost:8000`. For production, run `npm run build` and serve the `dist/` folder behind the Flask API or any static host.

## 8. Testing the API Manually

```powershell
curl -X POST http://localhost:8000/api/predict ^
  -F "audio=@path/to/sample.wav" | jq
```

Expect JSON with accent label, cuisine, age group (if classifier present), and confidence scores.

## 9. Documentation & GPU Tips

- Extended CUDA setup notes live in `docs/GPU_TRAINING_GUIDE.md`.
- A second README (e.g., deployment report) will also live under `docs/`.

## 10. Troubleshooting

- `ModuleNotFoundError: flask` → reinstall dependencies inside `.venv`.
- `Accent model not found` → ensure weights were downloaded to `models/`.
- `CUDA available: False` → verify NVIDIA drivers + install torch with `--index-url https://download.pytorch.org/whl/cu124`.
- React cannot reach API → verify Flask runs on `localhost:8000` or set `VITE_API_URL` env var before `npm run dev`.

## 11. Credits

Developed for the Indian accent + age-aware cuisine recommender project. Replace / extend sections as you finalize deployment and documentation.
