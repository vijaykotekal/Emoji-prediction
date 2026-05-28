from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
import csv
import os
import io
import tempfile
import json
import html
from typing import Optional
from typing import List
import sys

if os.environ.get('SPEECH_ANALYTICS_DISABLE_ML') == '1':
    class _BlockLibrosaImport:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == 'librosa' or fullname.startswith('librosa.'):
                raise ImportError('ML preload disabled by SPEECH_ANALYTICS_DISABLE_ML')
            return None

    sys.meta_path.insert(0, _BlockLibrosaImport())

# Optional ML deps — keep imports guarded so the API can run without them.
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    import soundfile as sf
    from librosa.core import resample as lr_resample
    from librosa.feature import melspectrogram as lr_melspectrogram
    ML_AVAILABLE = True
except Exception:
    ML_AVAILABLE = False

app = FastAPI(title='Emotion Demo API')
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Canonical six emotion labels
CANONICAL_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad']
EMOJI_MAP = {
    'angry': '\U0001F620',
    'disgust': '\U0001F922',
    'fear': '\U0001F628',
    'happy': '\U0001F60A',
    'neutral': '\U0001F610',
    'sad': '\U0001F622'
}

DATA_CSV = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'dataset_metadata.csv'))
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'web_frontend'))
REPORT_JSON = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'Results', 'text_classification_report.json'))
CONFUSION_MATRIX = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'Results', 'text_confusion_matrix.png'))
ARTIFACTS_ZIP = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'artifacts', 'artifacts.zip'))
TEXT_MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'Results', 'text_model.joblib'))
TEXT_VECTORIZER_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'Results', 'text_vectorizer.joblib'))

TEXT_MODEL = None
TEXT_VECTORIZER = None
try:
    import joblib
    if os.path.isfile(TEXT_MODEL_PATH) and os.path.isfile(TEXT_VECTORIZER_PATH):
        TEXT_MODEL = joblib.load(TEXT_MODEL_PATH)
        TEXT_VECTORIZER = joblib.load(TEXT_VECTORIZER_PATH)
except Exception as e:
    print('Failed to load text model:', e)


def frontend_file(name: str) -> str:
    return os.path.join(FRONTEND_DIR, name)


def safe_file_response(path: str):
    if not os.path.isfile(path):
        return JSONResponse({'detail': 'Not Found'}, status_code=404)
    return FileResponse(path)


@app.get('/static/{asset_path:path}')
async def static_asset(asset_path: str):
    requested_path = os.path.abspath(os.path.join(FRONTEND_DIR, asset_path))
    if not requested_path.startswith(FRONTEND_DIR + os.sep):
        return JSONResponse({'detail': 'Not Found'}, status_code=404)
    return safe_file_response(requested_path)


@app.get('/classification_report.json')
async def classification_report_file():
    return safe_file_response(REPORT_JSON)


@app.get('/confusion_matrix.png')
async def confusion_matrix_file():
    return safe_file_response(CONFUSION_MATRIX)


@app.get('/artifacts.zip')
async def artifacts_zip_file():
    return safe_file_response(ARTIFACTS_ZIP)


@app.get('/report', response_class=HTMLResponse)
async def report_page():
    report_text = 'No classification_report.json found.'
    if os.path.isfile(REPORT_JSON):
        with open(REPORT_JSON, 'r', encoding='utf-8') as fh:
            report_text = html.escape(json.dumps(json.load(fh), indent=2))
    with open(frontend_file('report.html'), 'r', encoding='utf-8') as fh:
        page = fh.read().replace('Loading...', report_text)
    return HTMLResponse(page)


@app.get('/report-data')
async def report_data():
    if not os.path.isfile(REPORT_JSON):
        return JSONResponse({'detail': 'Not Found'}, status_code=404)
    with open(REPORT_JSON, 'r', encoding='utf-8') as fh:
        return json.load(fh)


def simple_predict_from_text(text: str) -> Optional[str]:
    if not text:
        return None
    txt = text.lower()
    for k in ['happy','sad','angry','disgust','fear','surprise','neutral']:
        if k in txt:
            if k == 'surprise':
                return 'happy'
            return k
    return None


def predict_from_text_model(text: str):
    if not text or TEXT_MODEL is None or TEXT_VECTORIZER is None:
        return None, None
    try:
        X = TEXT_VECTORIZER.transform([text])
        pred = normalize_label(str(TEXT_MODEL.predict(X)[0]))
        scores = {label: 0.0 for label in CANONICAL_LABELS}
        if hasattr(TEXT_MODEL, 'predict_proba'):
            probs = TEXT_MODEL.predict_proba(X)[0]
            classes = getattr(TEXT_MODEL, 'classes_', [])
            for label, prob in zip(classes, probs):
                scores[normalize_label(str(label))] += float(prob)
        else:
            scores[pred] = 1.0
        total = sum(scores.values())
        if total > 0:
            scores = {label: value / total for label, value in scores.items()}
        return pred, scores
    except Exception as e:
        print('Text model inference failed:', e)
        return None, None


def simple_predict_from_filename(filename: str) -> Optional[str]:
    name = filename.lower()
    for k in ['_happy', '_sad', '_angry', '_disgust', '_fear', '_neutral', '_ps', '_pleasant_surprise', '_pleasant_surprised']:
        if k in name:
            if 'ps' in k or 'pleasant' in k:
                return 'happy'
            if 'happy' in k:
                return 'happy'
            if 'sad' in k:
                return 'sad'
            if 'angry' in k:
                return 'angry'
            if 'disgust' in k:
                return 'disgust'
            if 'fear' in k:
                return 'fear'
            if 'neutral' in k:
                return 'neutral'
    return None


# --- Model integration (optional) -------------------------------------------------
MODEL = None
LABEL2IDX = None
IDX2LABEL = None
AVAILABLE_MODELS = {}
SELECTED_MODEL_NAME = None
SR = 16000
N_MELS = 64
HOP_LENGTH = 160
WIN_LENGTH = 400

def normalize_label(lbl: str) -> str:
    if not lbl:
        return 'neutral'
    s = lbl.lower()
    # strip common dataset prefixes
    for prefix in ['oaf_', 'yaf_', 'oaf', 'yaf', 'x_']:
        if s.startswith(prefix):
            s = s[len(prefix):]
    # map variants
    if 'angry' in s:
        return 'angry'
    if 'disgust' in s:
        return 'disgust'
    if 'fear' in s:
        return 'fear'
    if 'happy' in s:
        return 'happy'
    if 'sad' in s:
        return 'sad'
    if 'neutral' in s:
        return 'neutral'
    if 'surprise' in s or 'pleasant' in s:
        # map surprise to happy to keep canonical six
        return 'happy'
    return 'neutral'

def discover_checkpoints(repo_root: str):
    global AVAILABLE_MODELS
    AVAILABLE_MODELS = {}
    exts = ('.pt', '.pth')
    for root, dirs, files in os.walk(repo_root):
        for f in files:
            if f.lower().endswith(exts):
                AVAILABLE_MODELS[f] = os.path.join(root, f)
    return AVAILABLE_MODELS

if ML_AVAILABLE:
    class SimpleCNN(nn.Module):
        def __init__(self, n_classes, in_ch=1):
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, 16, kernel_size=3, padding=1)
            self.bn1 = nn.BatchNorm2d(16)
            self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(32)
            self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm2d(64)
            self.pool = nn.AdaptiveAvgPool2d((1,1))
            self.fc = nn.Linear(64, n_classes)
        def forward(self, x):
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.max_pool2d(x, 2)
            x = F.relu(self.bn2(self.conv2(x)))
            x = F.max_pool2d(x, 2)
            x = F.relu(self.bn3(self.conv3(x)))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            return self.fc(x)

    def preprocess_wav_bytes(bts, sr=SR, n_mels=N_MELS):
        bio = io.BytesIO(bts)
        data, orig_sr = sf.read(bio)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        if orig_sr != sr and orig_sr > 0:
            try:
                data = lr_resample(data, orig_sr=orig_sr, target_sr=sr)
            except Exception:
                pass
        S = lr_melspectrogram(y=data, sr=sr, n_mels=n_mels, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, power=2.0)
        S = np.log1p(S)
        max_frames = int(np.ceil(1.8 * sr / HOP_LENGTH))
        if S.shape[1] < max_frames:
            pad_width = max_frames - S.shape[1]
            S = np.pad(S, ((0,0),(0,pad_width)), mode='constant')
        else:
            S = S[:, :max_frames]
        S = (S - S.mean()) / (S.std() + 1e-6)
        x = np.expand_dims(S, axis=0)  # channel
        x = np.expand_dims(x, axis=0)  # batch
        return torch.tensor(x).float()

    # Discover available checkpoints (including ones copied from Kaggle)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    discover_checkpoints(repo_root)
    # Default selection: prefer the organized artifact checkpoint.
    default_candidates = [
        os.path.join(repo_root, 'artifacts', 'model.pt'),
        os.path.join(repo_root, 'artifacts', 'kaggle_model.pt')
    ]
    selected_path = None
    for p in default_candidates:
        if os.path.exists(p):
            selected_path = p
            SELECTED_MODEL_NAME = os.path.basename(p)
            break
    # If none found, but discover_checkpoints found any, pick the first
    if selected_path is None and AVAILABLE_MODELS:
        SELECTED_MODEL_NAME = next(iter(AVAILABLE_MODELS.keys()))
        selected_path = AVAILABLE_MODELS[SELECTED_MODEL_NAME]

    if selected_path:
        try:
            ckpt = torch.load(selected_path, map_location='cpu')
            LABEL2IDX = ckpt.get('label2idx') if isinstance(ckpt, dict) else None
            n_classes = len(LABEL2IDX) if LABEL2IDX else len(CANONICAL_LABELS)
            MODEL = SimpleCNN(n_classes=n_classes)
            if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
                MODEL.load_state_dict(ckpt['model_state_dict'])
            else:
                # try direct load (fallback): skip
                pass
            MODEL.eval()
            IDX2LABEL = {v:k for k,v in (LABEL2IDX or {}).items()} if LABEL2IDX else None
            print('Loaded model from', selected_path)
        except Exception as e:
            print('Failed to load model from', selected_path, ':', e)


@app.get('/health')
async def health():
    return {'status':'ok'}


@app.get('/', response_class=HTMLResponse)
async def home():
    return FileResponse(frontend_file('index.html'))


@app.get('/text', response_class=HTMLResponse)
async def text_page():
    return FileResponse(frontend_file('text.html'))


@app.get('/audio', response_class=HTMLResponse)
async def audio_page():
    return FileResponse(frontend_file('audio.html'))


@app.get('/combined', response_class=HTMLResponse)
async def combined_page():
    return FileResponse(frontend_file('combined.html'))


@app.get('/microphone', response_class=HTMLResponse)
async def microphone_page():
    return FileResponse(frontend_file('microphone.html'))


@app.get('/batch', response_class=HTMLResponse)
async def batch_page():
    return FileResponse(frontend_file('batch.html'))


@app.post('/predict')
async def predict(file: Optional[UploadFile] = File(None), transcript: Optional[str] = Form(None)):
    # Prefer model prediction when available; fall back to heuristics
    pred = None
    scores = None

    # Try the trained text model first, then fall back to direct emotion words.
    if transcript:
        pred, scores = predict_from_text_model(transcript)
        if pred is None:
            pred = simple_predict_from_text(transcript)

    # If model is available and file provided, use it
    if file is not None and ML_AVAILABLE and MODEL is not None:
        try:
            bts = await file.read()
            x = preprocess_wav_bytes(bts)
            with torch.no_grad():
                logits = MODEL(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                pred_idx = int(logits.argmax(dim=1).item())
            if IDX2LABEL:
                raw_pred = IDX2LABEL.get(pred_idx, None)
            else:
                raw_pred = None
                if LABEL2IDX:
                    inv = {v:k for k,v in LABEL2IDX.items()}
                    raw_pred = inv.get(pred_idx, None)
            # build canonical scores by mapping raw labels
            scores = {lbl: 0.0 for lbl in CANONICAL_LABELS}
            if LABEL2IDX or IDX2LABEL:
                try:
                    for i, p in enumerate(probs):
                        # get raw label name for this index
                        raw_label = None
                        if IDX2LABEL:
                            raw_label = IDX2LABEL.get(i)
                        elif LABEL2IDX:
                            keys_sorted = list(sorted(LABEL2IDX.keys()))
                            if i < len(keys_sorted):
                                raw_label = keys_sorted[i]
                        if raw_label:
                            canon = normalize_label(raw_label)
                            scores[canon] = scores.get(canon, 0.0) + float(p)
                except Exception:
                    pass
            else:
                # unknown label mapping, put mass on predicted index
                if raw_pred:
                    scores[normalize_label(raw_pred)] = float(probs[pred_idx])
            raw_label_for_pred = raw_pred if 'raw_pred' in locals() else None
        except Exception as e:
            # model failed; fall back to heuristics
            print('Model inference failed:', e)
            pred = None

    # If no pred yet, try filename heuristic (only if a file was uploaded)
    if pred is None and file is not None:
        pred = simple_predict_from_filename(file.filename)

    # Normalize to canonical label
    pred = normalize_label(pred)

    # As final fallback, neutral
    if not pred:
        pred = 'neutral'

    # Ensure scores include canonical labels only
    if scores is None:
        scores = {k: 0.01 for k in CANONICAL_LABELS}
        scores[pred] = 0.9
    else:
        # normalize/clip to canonical keys
        new_scores = {k: float(scores.get(k, 0.0)) for k in CANONICAL_LABELS}
        # normalize to sum to 1 if possible
        ssum = sum(new_scores.values())
        if ssum > 0:
            new_scores = {k: v / ssum for k, v in new_scores.items()}
        scores = new_scores

    fname = file.filename if file is not None else ''
    return JSONResponse({
        'filename': fname,
        'predicted': pred,
        'emoji': EMOJI_MAP.get(pred, EMOJI_MAP['neutral']),
        'score': scores.get(pred, 0.0),
        'scores': scores,
    })


@app.get('/metadata')
async def metadata():
    # Return counts per folder/label using data/dataset_metadata.csv if available.
    if not os.path.exists(DATA_CSV):
        return {'error':'metadata CSV not found'}
    counts = {}
    try:
        with open(DATA_CSV, 'r', encoding='utf-8') as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                lbl = r.get('label') or r.get('folder')
                counts[lbl] = counts.get(lbl, 0) + 1
    except Exception as e:
        return {'error': str(e)}
    return {'counts': counts}


@app.get('/models')
async def list_models():
    # Return discovered checkpoint names and currently selected model
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    discover_checkpoints(repo_root)
    return {
        'available': list(AVAILABLE_MODELS.keys()),
        'selected': SELECTED_MODEL_NAME
    }


@app.post('/models/select')
async def select_model(model_name: str = Form(...)):
    global MODEL, LABEL2IDX, IDX2LABEL, SELECTED_MODEL_NAME
    if model_name not in AVAILABLE_MODELS:
        return JSONResponse({'error': 'model not found'}, status_code=404)
    path = AVAILABLE_MODELS[model_name]
    try:
        try:
            ckpt = torch.load(path, map_location='cpu')
            loaded_as = 'torch.load'
        except Exception as e_load:
            # try TorchScript load
            try:
                MODEL = torch.jit.load(path, map_location='cpu')
                MODEL.eval()
                LABEL2IDX = None
                IDX2LABEL = None
                SELECTED_MODEL_NAME = model_name
                return {'status': 'ok', 'selected': SELECTED_MODEL_NAME, 'note': 'loaded as torchscript'}
            except Exception as e_js:
                raise RuntimeError(f"load failed: {e_load}; torchscript load failed: {e_js}")

        LABEL2IDX = ckpt.get('label2idx') if isinstance(ckpt, dict) else None
        n_classes = len(LABEL2IDX) if LABEL2IDX else len(CANONICAL_LABELS)
        MODEL = SimpleCNN(n_classes=n_classes)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            MODEL.load_state_dict(ckpt['model_state_dict'])
        MODEL.eval()
        IDX2LABEL = {v:k for k,v in (LABEL2IDX or {}).items()} if LABEL2IDX else None
        SELECTED_MODEL_NAME = model_name
        return {'status': 'ok', 'selected': SELECTED_MODEL_NAME}
    except Exception as e:
        return JSONResponse({'error': str(e)}, status_code=500)


@app.post('/feedback')
async def feedback(filename: str = Form(...), original_label: str = Form(...), new_label: str = Form(...), note: Optional[str] = Form(None)):
    # Append relabel feedback to Results/mismatches_review/relabels.csv.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    review_dir = os.path.join(repo_root, 'Results', 'mismatches_review')
    os.makedirs(review_dir, exist_ok=True)
    out_path = os.path.join(review_dir, 'relabels.csv')
    header = ['timestamp','filename','original_label','new_label','note']
    import datetime
    row = {
        'timestamp': datetime.datetime.utcnow().isoformat(),
        'filename': filename,
        'original_label': original_label,
        'new_label': new_label,
        'note': note or ''
    }
    write_header = not os.path.exists(out_path)
    try:
        with open(out_path, 'a', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=header)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
    except Exception as e:
        return JSONResponse({'error': str(e)}, status_code=500)
    return JSONResponse({'status':'ok'})



@app.post('/predict_batch')
async def predict_batch(files: List[UploadFile] = File(...)):
    results = []
    for f in files:
        # reuse predict logic by constructing minimal form
        try:
            bts = await f.read()
            # call internal prediction (avoid HTTP roundtrip)
            # Use heuristics / model like /predict
            pred = None
            if ML_AVAILABLE and MODEL is not None:
                try:
                    x = preprocess_wav_bytes(bts)
                    with torch.no_grad():
                        logits = MODEL(x)
                        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                        pred_idx = int(logits.argmax(dim=1).item())
                    if IDX2LABEL:
                        pred = IDX2LABEL.get(pred_idx, None)
                except Exception:
                    pred = None
            if pred is None:
                pred = simple_predict_from_filename(f.filename) or 'neutral'
            # normalize to canonical labels and build canonical scores
            canon_pred = normalize_label(pred)
            scores = {k: 0.0 for k in CANONICAL_LABELS}
            # if probs available map indices to labels
            try:
                if 'probs' in locals():
                    for i, p in enumerate(probs):
                        raw_label = None
                        if IDX2LABEL:
                            raw_label = IDX2LABEL.get(i)
                        elif LABEL2IDX:
                            keys_sorted = list(sorted(LABEL2IDX.keys()))
                            if i < len(keys_sorted):
                                raw_label = keys_sorted[i]
                        if raw_label:
                            scores[normalize_label(raw_label)] += float(p)
            except Exception:
                pass
            # fallback: give mass to canon_pred
            if sum(scores.values()) == 0:
                scores = {k: 0.01 for k in CANONICAL_LABELS}
                scores[canon_pred] = 0.9
            # normalize
            ssum = sum(scores.values())
            if ssum > 0:
                scores = {k: v/ssum for k,v in scores.items()}
            results.append({'filename': f.filename, 'predicted': canon_pred, 'scores': scores, 'emoji': EMOJI_MAP.get(canon_pred, EMOJI_MAP['neutral'])})
        except Exception as e:
            results.append({'filename': getattr(f,'filename',None), 'error': str(e)})
    return JSONResponse({'results': results})


@app.post('/export_mismatch')
async def export_mismatch(file: UploadFile = File(...), original_label: Optional[str] = Form(None)):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    review_dir = os.path.join(repo_root, 'Results', 'mismatches_review')
    originals = os.path.join(review_dir, 'originals')
    os.makedirs(originals, exist_ok=True)
    out_csv = os.path.join(review_dir, 'exported.csv')
    import shutil, datetime
    try:
        data = await file.read()
        dest_name = f"export_{int(datetime.datetime.utcnow().timestamp())}_{file.filename}"
        dest_path = os.path.join(originals, dest_name)
        with open(dest_path, 'wb') as fh:
            fh.write(data)
        # append to CSV
        write_header = not os.path.exists(out_csv)
        with open(out_csv, 'a', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=['timestamp','saved_filename','orig_filename','original_label'])
            if write_header:
                writer.writeheader()
            writer.writerow({'timestamp': datetime.datetime.utcnow().isoformat(), 'saved_filename': dest_name, 'orig_filename': file.filename, 'original_label': original_label or ''})
    except Exception as e:
        return JSONResponse({'error': str(e)}, status_code=500)
    return JSONResponse({'status':'ok','saved': dest_name})
