import os
import csv
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import soundfile as sf
from librosa.core import resample as lr_resample
from librosa.feature import melspectrogram as lr_melspectrogram

# Paths
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
META = os.path.join(ROOT, 'data', 'dataset_metadata.csv')
MODEL_P = os.path.join(ROOT, 'artifacts', 'model.pt')
OUT_DIR = os.path.join(ROOT, 'Results')
OUT_PRED = os.path.join(OUT_DIR, 'predictions.csv')
OUT_MM = os.path.join(OUT_DIR, 'mismatches.csv')

SR = 16000
N_MELS = 64
HOP_LENGTH = 160
WIN_LENGTH = 400

def normalize_emotion_label(label):
    label = str(label).lower()
    for prefix in ('oaf_', 'yaf_'):
        if label.startswith(prefix):
            label = label[len(prefix):]
    if label == 'pleasant_surprised':
        return 'pleasant_surprise'
    return label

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


def preprocess_file(path, sr=SR, n_mels=N_MELS):
    data, orig_sr = sf.read(path)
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


if not os.path.exists(MODEL_P):
    print('model.pt not found at', MODEL_P)
    raise SystemExit(1)
os.makedirs(OUT_DIR, exist_ok=True)

ckpt = torch.load(MODEL_P, map_location='cpu')
LABEL2IDX = ckpt.get('label2idx') or {}
if LABEL2IDX:
    idx2label = {v:k for k,v in LABEL2IDX.items()}
    n_classes = len(LABEL2IDX)
else:
    # fallback
    labels = ['angry','disgust','fear','happy','neutral','pleasant_surprise','sad']
    idx2label = {i:labels[i] for i in range(len(labels))}
    n_classes = len(labels)

model = SimpleCNN(n_classes)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

rows = []
mismatches = []

with open(META, 'r', encoding='utf-8') as fh:
    reader = csv.DictReader(fh)
    for r in reader:
        rel = r['relative_path']
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            # try without joining
            if os.path.exists(rel):
                path = rel
            else:
                print('Missing audio:', path)
                continue
        true_label = normalize_emotion_label(r.get('label') or r.get('folder') or '')
        try:
            x = preprocess_file(path)
            with torch.no_grad():
                logits = model(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                pred_idx = int(logits.argmax(dim=1).item())
                raw_pred_label = idx2label.get(pred_idx, None)
                pred_label = normalize_emotion_label(raw_pred_label)
        except Exception as e:
            print('Failed processing', path, e)
            continue
        scores = {}
        for i in range(len(probs)):
            label = normalize_emotion_label(idx2label[i])
            scores[label] = scores.get(label, 0.0) + float(probs[i])
        top_score = float(scores.get(pred_label, probs[pred_idx]))
        rows.append({
            'path': path,
            'filename': os.path.basename(path),
            'true_label': true_label,
            'predicted': pred_label,
            'score': top_score,
            'scores': json.dumps(scores)
        })
        if pred_label != true_label:
            mismatches.append(rows[-1])

# write predictions
import pandas as pd
pd.DataFrame(rows).to_csv(OUT_PRED, index=False)
print('Wrote', OUT_PRED, 'rows=', len(rows))
# write mismatches
pd.DataFrame(mismatches).to_csv(OUT_MM, index=False)
print('Wrote', OUT_MM, 'mismatches=', len(mismatches))
