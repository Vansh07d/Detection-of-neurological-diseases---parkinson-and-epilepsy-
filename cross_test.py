import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, f1_score

MODEL_PATH = "final_model.pth"
TEST_DATA_PATH = "HuGaDB_v2_various_01_00.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = pd.read_csv(TEST_DATA_PATH)
df = df.select_dtypes(include=[np.number])

data_full = df.values.astype(np.float32)

variances = np.var(data_full, axis=0)
top_indices = np.argsort(variances)[-16:]
data = data_full[:, top_indices]

mean = np.mean(data, axis=0)
std = np.std(data, axis=0) + 1e-8
data = (data - mean) / std

window_size = 128
stride = 64

signals = []
features = []

for i in range(0, len(data) - window_size, stride):
    window = data[i:i+window_size]
    signals.append(window)

    feat = []
    feat.extend(np.mean(window, axis=0))
    feat.extend(np.std(window, axis=0))
    feat.extend(np.var(window, axis=0))

    feat = np.array(feat)

    if len(feat) > 49:
        feat = feat[:49]
    else:
        feat = np.pad(feat, (0, 49-len(feat)))

    features.append(feat)

X_signal = torch.tensor(np.array(signals), dtype=torch.float32)
X_features = torch.tensor(np.array(features), dtype=torch.float32)

y = torch.zeros(len(X_signal), dtype=torch.long)

dataset = TensorDataset(X_signal, X_features, y)
loader = DataLoader(dataset, batch_size=64)

import torch.nn as nn
import torch.nn.functional as F

class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(16, 32, 5, padding=2)
        self.conv2 = nn.Conv1d(32, 64, 5, padding=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        x = x.permute(0,2,1)
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        return x

class PositionalEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        pe = torch.zeros(500, d_model)
        pos = torch.arange(0, 500).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-np.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.pe = pe.unsqueeze(0)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)].to(x.device)

class TransformerBlock(nn.Module):
    def __init__(self, d_model=320):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, d_model)
        )

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ff(x))
        return x

class GaitModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = CNNEncoder()
        self.proj = nn.Linear(64, 320)
        self.feature_fc = nn.Linear(49, 320)
        self.fusion = nn.Linear(640, 320)

        self.pos = PositionalEncoding(320)
        self.trans1 = TransformerBlock(320)
        self.trans2 = TransformerBlock(320)

        self.attn_pool = nn.Linear(320, 1)

        self.cls = nn.Sequential(
            nn.Linear(320, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, s, f):
        x = self.cnn(s).permute(0,2,1)
        x = self.proj(x)

        f = self.feature_fc(f).unsqueeze(1).expand(-1, x.size(1), -1)

        x = torch.cat([x,f], dim=-1)
        x = self.fusion(x)

        x = self.pos(x)
        x = self.trans1(x)
        x = self.trans2(x)

        weights = torch.softmax(self.attn_pool(x), dim=1)
        x = (x * weights).sum(dim=1)

        out = self.cls(x)
        return out

model = GaitModel().to(device)

state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
model.load_state_dict(state_dict, strict=False)

model.eval()

all_probs = []

with torch.no_grad():
    for s, f, _ in loader:
        s, f = s.to(device), f.to(device)

        out = model(s, f)
        probs = torch.softmax(out, dim=1)[:,1].cpu().numpy()

        all_probs.extend(probs)

all_probs = np.array(all_probs)

final_prob = np.mean(all_probs)
final_pred = int(final_prob > 0.5)

print("Final Probability:", final_prob)
print("Final Prediction:", final_pred)