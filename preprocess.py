import os
import numpy as np
import torch

# =========================
# CONFIG
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FOLDER = os.path.join(BASE_DIR, "data")

WINDOW_SIZE = 128
STEP_SIZE = 64
REDUCTION_RATIO = 0.4

# =========================
# NORMALIZATION
# =========================
def normalize(signal):
    mean = np.mean(signal, axis=0)
    std = np.std(signal, axis=0) + 1e-8
    return (signal - mean) / std

# =========================
# LOAD GAIT FILE
# =========================
def load_gait(file_path):
    try:
        data = np.genfromtxt(file_path, skip_header=1, invalid_raise=False)

        data = data[~np.isnan(data).all(axis=1)]
        data = np.nan_to_num(data)

        print(f"Loaded {os.path.basename(file_path)} shape:", data.shape)

        if data.shape[1] < 17:
            print(f"❌ Skipping {file_path} (invalid columns)")
            return None

        return data[:, 1:17]

    except Exception as e:
        print(f"❌ Error loading {file_path}: {e}")
        return None

# =========================
# WINDOWING
# =========================
def create_windows(signal):
    windows = []
    if len(signal) < WINDOW_SIZE:
        return windows

    for i in range(0, len(signal) - WINDOW_SIZE, STEP_SIZE):
        windows.append(signal[i:i+WINDOW_SIZE])

    return windows

# =========================
# LABELS
# =========================
def get_label(filename):
    if "Pt" in filename:
        return 1
    elif "Co" in filename:
        return 0
    return None

def get_domain_label(filename):
    if filename.startswith("Ga"):
        return 0
    elif filename.startswith("Ju"):
        return 1
    elif filename.startswith("Si"):
        return 2
    return None

# =========================
# FILE FILTER
# =========================
def is_gait_file(file):
    return file.startswith(("Ga", "Ju", "Si"))

# =========================
# FEATURES
# =========================
def extract_features(window):
    var = np.var(window, axis=0)

    mean = np.mean(window, axis=0)
    std = np.std(window, axis=0)
    cv = std / (mean + 1e-8)

    energy = np.sum(window**2, axis=0)

    left = window[:, :8]
    right = window[:, 8:]
    asym = np.abs(np.mean(left) - np.mean(right))

    return np.concatenate([var, cv, energy, [asym]])

# =========================
# REDUCTION (BALANCED + DOMAIN SAFE)
# =========================
def reduce_dataset(X_signal, X_features, y, domains, ratio=0.15):
    X_signal = X_signal.numpy()
    X_features = X_features.numpy()
    y = y.numpy()
    domains = domains.numpy()

    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]

    n0 = int(len(idx_0) * ratio)
    n1 = int(len(idx_1) * ratio)

    idx_0_sampled = np.random.choice(idx_0, n0, replace=False)
    idx_1_sampled = np.random.choice(idx_1, n1, replace=False)

    final_idx = np.concatenate([idx_0_sampled, idx_1_sampled])
    np.random.shuffle(final_idx)

    return (
        torch.tensor(X_signal[final_idx], dtype=torch.float32),
        torch.tensor(X_features[final_idx], dtype=torch.float32),
        torch.tensor(y[final_idx], dtype=torch.long),
        torch.tensor(domains[final_idx], dtype=torch.long),
    )

# =========================
# MAIN
# =========================
def preprocess():
    X_signal = []
    X_features = []
    y = []
    domains = []

    print("📂 Reading from:", DATA_FOLDER)

    for file in os.listdir(DATA_FOLDER):

        if not file.endswith(".txt"):
            continue

        if not is_gait_file(file):
            print(f"⚠️ Skipping non-gait file: {file}")
            continue

        path = os.path.join(DATA_FOLDER, file)

        signal = load_gait(path)
        if signal is None:
            continue

        signal = normalize(signal)
        windows = create_windows(signal)

        label = get_label(file)
        domain_label = get_domain_label(file)

        if label is None or domain_label is None:
            continue

        print(f"✅ {file} → windows: {len(windows)}")

        for w in windows:
            X_signal.append(w)
            X_features.append(extract_features(w))
            y.append(label)
            domains.append(domain_label)

    if len(X_signal) == 0:
        print("❌ No samples created.")
        return

    X_signal = torch.tensor(np.array(X_signal), dtype=torch.float32)
    X_features = torch.tensor(np.array(X_features), dtype=torch.float32)
    y = torch.tensor(np.array(y), dtype=torch.long)
    domains = torch.tensor(np.array(domains), dtype=torch.long)

    print("\n📊 Original dataset:", X_signal.shape)

    # 🔥 Apply reduction
    X_signal, X_features, y, domains = reduce_dataset(
        X_signal, X_features, y, domains, REDUCTION_RATIO
    )

    print("\n📉 After reduction:")
    print("Signals:", X_signal.shape)
    print("Domains:", domains.shape, torch.unique(domains))

    # Save
    save_path = os.path.join(BASE_DIR, "gait_dataset_small.pt")

    torch.save({
        "signal": X_signal,
        "features": X_features,
        "labels": y,
        "domains": domains  # 🔥 KEY ADDITION
    }, save_path)

    print(f"\n💾 Saved at: {save_path}")

# =========================
# RUN
# =========================
if __name__ == "__main__":
    preprocess()