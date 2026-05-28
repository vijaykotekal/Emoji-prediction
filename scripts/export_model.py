import torch
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ARTIFACTS = os.path.join(ROOT, 'artifacts')
MODEL_PATH = os.path.join(ARTIFACTS, 'model.pt')
OUT_SCRIPTED = os.path.join(ARTIFACTS, 'model_scripted.pt')
OUT_ONNX = os.path.join(ARTIFACTS, 'model.onnx')

if not os.path.exists(MODEL_PATH):
    print('model.pt not found at', MODEL_PATH)
    raise SystemExit(1)

ckpt = torch.load(MODEL_PATH, map_location='cpu')
label2idx = ckpt.get('label2idx')
num_classes = len(label2idx) if label2idx else 7

# Recreate the SimpleCNN used in the notebook
import torch.nn as nn
import torch.nn.functional as F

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

model = SimpleCNN(num_classes)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

# TorchScript
print('Saving TorchScript to', OUT_SCRIPTED)
scripted = torch.jit.script(model)
scripted.save(OUT_SCRIPTED)

# ONNX export: prepare dummy input (1,1,64,180)
import torch
dummy = torch.randn(1,1,64,180)
print('Exporting ONNX to', OUT_ONNX)
torch.onnx.export(model, dummy, OUT_ONNX, opset_version=13, input_names=['input'], output_names=['output'])
print('Export completed')
