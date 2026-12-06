# ✍️ AI Handwritten Digit Recognizer

Draw a digit from **0 to 9** on the canvas — a real machine-learning model
tells you what you drew, how confident it is, and its top 3 guesses.

Built with **FastAPI + scikit-learn**, with a clean single-page frontend
(plain HTML/CSS/JS — no build step).

---

## ✨ Features

- **Draw-and-predict** — sketch a digit with your mouse or finger; the canvas
  is downscaled to the 8×8 grid the model was trained on and predicted live.
- **Confidence + top 3 guesses** — not just the answer, but how sure the model
  is, and which other digits it considered.
- **Try a sample** — loads a real handwritten digit from the test set, so you
  can see a correct prediction instantly.
- **Model info panel** — shows the model, dataset, and measured accuracy.
- **Private by design** — everything runs locally, offline. No data leaves
  your machine, no API key, no model download.

## 🧠 How the AI works

A **Support Vector Classifier (RBF kernel, C=10, gamma=0.001)** trained on the
classic sklearn handwritten-digits dataset — **1,797 greyscale 8×8 images** of
digits 0–9. Its decision scores are turned into honest probabilities with
sigmoid calibration, so the confidence percentage actually means something.

| Split | Size | Accuracy |
|---|---|---|
| Train | 1,437 images | 100.0% |
| Test (held out) | 360 images | **98.9%** |

Your drawing is shrunk to an 8×8 grid of brightness values (0 = black,
16 = brightest stroke) — exactly the format the model was trained on —
and the model picks the digit whose pattern matches best.

**Honest note:** the model only ever saw clean 8×8 scans. Messy, tiny, or
off-centre drawings score worse — draw big and in the middle, like on paper.

## 🛠️ Tech stack

- **Backend:** Python 3.10+, FastAPI, Pydantic, Uvicorn, scikit-learn
- **Frontend:** plain HTML, CSS, JavaScript — no framework, no build step
- **Tests:** pytest + FastAPI TestClient

## 📁 Project structure

```
ai-digit-recognizer/
├── backend/
│   └── app/
│       ├── __init__.py
│       ├── main.py        # FastAPI app: routes + serves the frontend
│       ├── model.py       # Trains the SVC on load_digits, predicts
│       └── schemas.py     # Pydantic request/response schemas
├── frontend/
│   ├── index.html         # The drawing page
│   ├── styles.css
│   └── app.js             # Canvas drawing + 280x280 -> 8x8 downscale
├── examples/
│   └── sample-digit-3.json  # A real "3" from the test set (64 pixels)
├── tests/
│   ├── test_model.py      # Training, accuracy, prediction tests
│   └── test_api.py        # Endpoint, validation, end-to-end tests
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.app.main:app --reload
```

Then open **http://127.0.0.1:8000** — draw a digit and hit **Predict**.

## 🧪 Run the tests

```bash
pytest tests/ -v
```

12 tests: model accuracy (≥95% required), per-digit predictions, API
validation (wrong length / out-of-range pixels → 422), example endpoint,
and the homepage.

## 🔌 API

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/api/health` | Liveness check |
| GET | `/api/model-info` | Model, dataset, train/test accuracy |
| POST | `/api/predict` | `{"pixels": [64 numbers 0..16]}` → digit + confidence + probabilities |
| GET | `/api/example/{digit}` | A real example image of that digit from the test set |
| GET | `/` | The drawing page |

Example:

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d "$(jq '{pixels: .pixels}' examples/sample-digit-3.json)"
# {"digit": 3, "confidence": 0.9339, "probabilities": {"0": 0.0, ..., "3": 0.9339, ...}}
```

## 📄 License

MIT — see [LICENSE](LICENSE).
