import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import accuracy_score, precision_score, f1_score
import matplotlib.pyplot as plt
import numpy as np

# =========================
# LOAD DATA
# =========================
data = torch.load("gait_dataset_small.pt")

X_signal = data["signal"]
X_features = data["features"]
y = data["labels"]
domains = data["domains"]

dataset = TensorDataset(X_signal, X_features, y, domains)

# TRAIN / VAL SPLIT
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# GRL
# =========================
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None

def grad_reverse(x, lambda_=1.0):
    return GradReverse.apply(x, lambda_)

# =========================
# CNN
# =========================
class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(16, 32, 5, padding=2)
        self.conv2 = nn.Conv1d(32, 64, 5, padding=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        return x

# =========================
# POSITIONAL ENCODING
# =========================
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

# =========================
# TRANSFORMER
# =========================
class TransformerBlock(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(512, d_model)
        )

    def forward(self, x):
        attn_out, attn_weights = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ff(x))
        return x, attn_weights

# =========================
# MODEL
# =========================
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

        # 🔥 NEW: Attention pooling
        self.attn_pool = nn.Linear(320, 1)

        self.cls = nn.Sequential(
            nn.Linear(320, 64),
            nn.ReLU(),
            nn.Dropout(0.3),   # slightly reduced
            nn.Linear(64, 2)
        )

        self.dom = nn.Sequential(
            nn.Linear(320, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )

    def forward(self, s, f, lam=1.0):
        x = self.cnn(s).permute(0,2,1)
        x = self.proj(x)

        f = self.feature_fc(f).unsqueeze(1).expand(-1, x.size(1), -1)

        x = torch.cat([x,f], dim=-1)
        res = x
        x = self.fusion(x)
        x = x + res[:, :, :320]   # residual connection

        # 🔥 NEW: dropout for better generalization
        x = F.dropout(x, p=0.2, training=self.training)

        x = self.pos(x)
        x, _ = self.trans1(x)
        x, attn = self.trans2(x)
        weights = torch.softmax(self.attn_pool(x) * 1.5, dim=1)
        attn_out = (x * weights).sum(dim=1)
        max_out = torch.max(x, dim=1)[0]
        mean_out = x.mean(dim=1)
        x = attn_out + 0.2 * mean_out

        out = self.cls(x)
        dom = self.dom(grad_reverse(x, lam))

        return out, dom, attn

# =========================
# SETUP
# =========================
model = GaitModel().to(device)

EPOCHS = 50

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-4,
    weight_decay=5e-4
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS,
    eta_min=1e-6
)

ce = nn.CrossEntropyLoss(label_smoothing=0.05)

# =========================
# TRAINING
# =========================

for epoch in range(EPOCHS):
    model.train()

    # GRL schedule
    p = epoch / EPOCHS
    lambda_grl = 2 / (1 + torch.exp(torch.tensor(-10 * p))) - 1
    lambda_grl = lambda_grl.item()

    for s,f,yb,db in train_loader:
        s,f,yb,db = s.to(device),f.to(device),yb.to(device),db.to(device)

        optimizer.zero_grad()

        out, dom, _ = model(s,f,lambda_grl)

        loss = ce(out,yb)

        loss.backward()
        optimizer.step()

    scheduler.step()
    if epoch > 35:
        for g in optimizer.param_groups:
            g['lr'] = 5e-5

    # =========================
    # VALIDATION
    # =========================
    model.eval()
    yt, yp = [], []

    with torch.no_grad():
        for s,f,yb,db in val_loader:
            s,f = s.to(device),f.to(device)

            out,_,_ = model(s,f)
            preds = torch.argmax(out,1).cpu().numpy()

            yp.extend(preds)
            yt.extend(yb.numpy())

    acc = accuracy_score(yt,yp)
    prec = precision_score(yt,yp)
    f1 = f1_score(yt,yp)

    print(f"Epoch {epoch+1} | Acc: {acc:.4f} | Prec: {prec:.4f} | F1: {f1:.4f}")

# =========================
# ATTENTION VIS
# =========================
def show_attention(model, loader):
    model.eval()
    for s, f, _, _ in loader:
        s, f = s.to(device), f.to(device)

        _, _, attn = model(s, f)

        attn = attn[0].detach().cpu().numpy()

        plt.imshow(attn, cmap="hot")
        plt.title("Attention Map")
        plt.colorbar()
        plt.show()
        break

show_attention(model, val_loader)

# =========================
# SAVE
# =========================
torch.save(model.state_dict(),"final_model.pth")
print("✅ Model saved")

