# Emotion Demo Web App

## Requirements
- Python 3.8+

## Setup (backend)

1. Create a virtualenv and activate it

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r web_backend/requirements.txt
```

2. Run the backend

```powershell
uvicorn web_backend.app.main:app --reload --port 8000
```

3. Open http://127.0.0.1:8000/ in your browser.

Notes:
- `/predict` accepts `file` (WAV) and optional `transcript` form field.
- This scaffold uses a simple heuristic predictor; replace `predict` logic with your trained model.
