# web_backend

FastAPI backend for emotion prediction using the TESS model.

Requirements

- Python 3.10+
- Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install librosa soundfile onnx onnxruntime
```

Running the server

```bash
uvicorn web_backend.app.main:app --reload --port 8000
```

Smoke test (Windows PowerShell - use `curl.exe` to avoid aliasing):

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -F "file=@D:/project/project/data/TESS Toronto emotional speech set data/YAF_fear/YAF_rat_fear.wav"
```

Endpoints

- `POST /predict` - file upload form field `file` (wav). Optional form field `transcript` to bias prediction.
- `GET /metadata` - returns dataset counts using `data/dataset_metadata.csv`.
- `GET /health` - health check.

Notes

- The server will try to load `artifacts/model.pt`.
- `artifacts/model.onnx` and `artifacts/model_scripted.pt` are available for alternative serving approaches.
- For production, consider serving the ONNX model with an optimized runtime or converting to a container image.
