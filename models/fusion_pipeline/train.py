import os
import pandas as pd
import joblib
import torch
import torch.nn as nn
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
META = os.path.join(ROOT, 'data', 'dataset_metadata.csv')
OUT = os.path.join(ROOT, 'Results')
os.makedirs(OUT, exist_ok=True)


def normalize_emotion_label(label):
    label = str(label).lower()
    for prefix in ('oaf_', 'yaf_'):
        if label.startswith(prefix):
            label = label[len(prefix):]
    if label == 'pleasant_surprised':
        return 'pleasant_surprise'
    return label


class SpeechEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        # Match architecture in speech_pipeline.train.SimpleCNN.
        self.conv1 = nn.Conv2d(1,16,3,padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16,32,3,padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32,64,3,padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.AdaptiveAvgPool2d((1,1))

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = nn.functional.max_pool2d(x,2)
        x = torch.relu(self.bn2(self.conv2(x)))
        x = nn.functional.max_pool2d(x,2)
        x = torch.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return x


def load_speech_encoder(model_path):
    device = torch.device('cpu')
    enc = SpeechEncoder()
    state = torch.load(model_path, map_location='cpu')
    sd = state.get('model_state_dict', state)
    enc_state = {k.replace('conv','conv').replace('bn','bn'):v for k,v in sd.items() if any(k.startswith(x) for x in ['conv','bn'])}
    try:
        enc.load_state_dict(enc_state, strict=False)
    except Exception:
        pass
    enc.eval()
    return enc


def speech_embedding(enc, x):
    # x is a numpy log-mel array with shape (1, n_mels, frames).
    x = torch.tensor(np.expand_dims(x, 0)).float()
    with torch.no_grad():
        emb = enc(x)
    return emb.numpy().squeeze()


def main():
    # Need text vectorizer + speech embeddings; rely on Results/text_vectorizer.joblib if exists
    df = pd.read_csv(META)
    if 'filename' not in df.columns:
        if 'relative_path' in df.columns:
            df['filename'] = df['relative_path'].apply(lambda p: os.path.basename(p))
        else:
            raise RuntimeError('No filename in metadata')

    # load text vectorizer
    vec_path = os.path.join(OUT, 'text_vectorizer.joblib')
    model_path = os.path.join(ROOT, 'artifacts', 'model.pt')
    if not os.path.exists(vec_path) or not os.path.exists(model_path):
        print('Missing text vectorizer or speech model; run text and speech pipelines first')
        return
    vec = joblib.load(vec_path)

    # prepare texts same as text pipeline
    if 'transcript' in df.columns:
        texts = df['transcript'].fillna('').astype(str)
    else:
        texts = df['filename'].apply(lambda s: s.replace('.wav','').replace('_',' '))
    X_text = vec.transform(texts)

    # Ensure the speech pipeline can be imported without requiring package setup.
    import sys
    speech_pipeline = os.path.join(ROOT, 'models', 'speech_pipeline')
    if speech_pipeline not in sys.path:
        sys.path.insert(0, speech_pipeline)
    from train import load_audio, log_mel
    enc = load_speech_encoder(model_path)
    emb_list = []
    for p in df.get('relative_path', df.get('path', df['filename'])):
        full = p
        if not os.path.isabs(full):
            full = os.path.join(ROOT, full)
        try:
            y, sr = load_audio(full)
            S = log_mel(y)
            # S shape (n_mels, frames)
            # ensure shape (1, n_mels, frames)
            if S.ndim==2:
                arr = np.expand_dims(S, 0)
            else:
                arr = S
            emb = speech_embedding(enc, arr)
        except Exception:
            emb = np.zeros(64,)
        emb_list.append(emb)

    X_speech = np.vstack(emb_list)
    # combine features: concatenate dense speech emb + sparse text features
    from scipy.sparse import hstack
    X_comb = hstack([X_text, X_speech])

    labels = df['label'].apply(normalize_emotion_label)
    Xtr, Xte, ytr, yte = train_test_split(X_comb, labels, test_size=0.2, stratify=labels, random_state=42)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(Xtr, ytr)

    preds = clf.predict(Xte)
    report = classification_report(yte, preds, output_dict=True)
    with open(os.path.join(OUT, 'fusion_classification_report.json'), 'w') as f:
        json.dump(report, f, indent=2)

    cm = confusion_matrix(yte, preds, labels=sorted(labels.unique()))
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=sorted(labels.unique()), yticklabels=sorted(labels.unique()))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Fusion Confusion Matrix')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fusion_confusion_matrix.png'))

    joblib.dump(clf, os.path.join(OUT, 'fusion_model.joblib'))
    print('Fusion pipeline: saved model and reports to', OUT)


if __name__ == '__main__':
    main()
