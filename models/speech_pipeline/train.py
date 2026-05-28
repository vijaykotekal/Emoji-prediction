import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
from librosa.core import resample as lr_resample
from librosa.feature import melspectrogram as lr_melspectrogram
from sklearn.model_selection import train_test_split

# Config
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
META = os.path.join(ROOT, 'data', 'dataset_metadata.csv')
ARTIFACTS = os.path.join(ROOT, 'artifacts')
SR = 16000
N_MELS = 64
HOP_LENGTH = 160
WIN_LENGTH = 400
BATCH_SIZE = 32
EPOCHS = 5
PATIENCE = 2
DEVICE = torch.device('cpu')


def normalize_emotion_label(label):
    label = str(label).lower()
    for prefix in ('oaf_', 'yaf_'):
        if label.startswith(prefix):
            label = label[len(prefix):]
    if label == 'pleasant_surprised':
        return 'pleasant_surprise'
    return label


def load_metadata(meta_csv=META):
    df = pd.read_csv(meta_csv)
    # use relative_path column if present
    if 'relative_path' in df.columns:
        df['path'] = df['relative_path'].apply(lambda p: p if os.path.isabs(p) else os.path.join(ROOT, p))
    elif 'path' in df.columns:
        df['path'] = df['path'].apply(lambda p: p if os.path.isabs(p) else os.path.join(ROOT, p))
    else:
        raise RuntimeError('No path column in metadata')
    df['label'] = df['label'].apply(normalize_emotion_label)
    labels = sorted(df['label'].unique())
    label2idx = {l:i for i,l in enumerate(labels)}
    df['label_idx'] = df['label'].map(label2idx)
    return df, label2idx


def load_audio(path, sr=SR):
    data, orig_sr = sf.read(path)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    if orig_sr != sr and orig_sr > 0:
        try:
            data = lr_resample(data, orig_sr=orig_sr, target_sr=sr)
        except Exception:
            pass
    return data, sr


def log_mel(y, sr=SR, n_mels=N_MELS):
    S = lr_melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=HOP_LENGTH, win_length=WIN_LENGTH, power=2.0)
    S = np.log1p(S)
    return S


class AudioDataset(Dataset):
    def __init__(self, df, sr=SR, n_mels=N_MELS):
        self.df = df.reset_index(drop=True)
        self.sr = sr
        self.n_mels = n_mels
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        y, _ = load_audio(row['path'], sr=self.sr)
        S = log_mel(y, sr=self.sr, n_mels=self.n_mels)
        max_frames = int(np.ceil(1.8 * self.sr / HOP_LENGTH))
        if S.shape[1] < max_frames:
            pad_width = max_frames - S.shape[1]
            S = np.pad(S, ((0,0),(0,pad_width)), mode='constant')
        else:
            S = S[:, :max_frames]
        S = (S - S.mean()) / (S.std() + 1e-6)
        x = np.expand_dims(S, axis=0)
        return torch.tensor(x).float(), torch.tensor(row['label_idx'], dtype=torch.long)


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


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for x,y in loader:
        x = x.to(device).float()
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += x.size(0)
    return total_loss/total, correct/total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device).float()
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)
    return total_loss/total, correct/total


def main():
    os.makedirs(ARTIFACTS, exist_ok=True)
    df, label2idx = load_metadata()
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label_idx'], random_state=42)
    train_df, val_df = train_test_split(train_df, test_size=0.1, stratify=train_df['label_idx'], random_state=42)
    print('sizes:', len(train_df), len(val_df), len(test_df))

    train_ds = AudioDataset(train_df)
    val_ds = AudioDataset(val_df)
    test_ds = AudioDataset(test_df)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    n_classes = len(label2idx)
    model = SimpleCNN(n_classes)
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_val = 0.0
    patience_counter = 0
    best_state = None
    for epoch in range(1, EPOCHS+1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
        print(f'Epoch {epoch}: train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}')
        if val_acc > best_val:
            best_val = val_acc
            patience_counter = 0
            best_state = model.state_dict()
            # try save locally
            try:
                out_path = os.path.join(ARTIFACTS, 'model.pt')
                torch.save({'model_state_dict': best_state, 'label2idx': label2idx}, out_path)
                print('Saved best model to', out_path)
            except Exception as e:
                print('Failed to save model:', e)
        else:
            patience_counter += 1
            print(f'No improvement, patience {patience_counter}/{PATIENCE}')
            if patience_counter >= PATIENCE:
                print('Early stopping triggered')
                break

    # final eval on test
    if best_state is not None:
        model.load_state_dict(best_state)
    test_loss, test_acc = validate(model, test_loader, criterion, DEVICE)
    print('Test acc:', test_acc)

if __name__ == '__main__':
    main()
