import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
)

# ==========================================
# KONFIGURASI TUGAS P10B
# NIM  : 251552010025
# Nama : Dea Hesti Handayani
# ==========================================
DATA_PATH = "transaksi_fraud.csv"
OUTPUT_DIR = "hasil"
SEED = 42
HIDDEN_LAYERS = [24, 12]
LR = 0.03
BETA_MAIN = 0.8
BATCH_SIZE = 64
MAX_EPOCHS = 100

os.makedirs(OUTPUT_DIR, exist_ok=True)


# 1. Praproses data
def load_and_preprocess(csv_path: str, seed: int = 42):
    df = pd.read_csv(csv_path)

    target_col = "is_fraud"
    y = df[target_col].values.astype(np.float64)
    X_df = df.drop(columns=[target_col, "transaction_id"])

    # One-hot encoding untuk kolom kategorikal
    cat_cols = ["merchant_category", "channel"]
    X_df = pd.get_dummies(X_df, columns=cat_cols, drop_first=False, dtype=float)
    X = X_df.values.astype(np.float64)

    # Split stratified 70 / 15 / 15 dengan seed 42
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )

    # Standardisasi HANYA di-fit di data latih
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    print(f"Total fitur setelah one-hot: {X.shape[1]}")
    print(f"Split -> Train: {len(y_train)} (fraud: {int(y_train.sum())}, {y_train.mean()*100:.2f}%)")
    print(f"Split -> Val  : {len(y_val)} (fraud: {int(y_val.sum())}, {y_val.mean()*100:.2f}%)")
    print(f"Split -> Test : {len(y_test)} (fraud: {int(y_test.sum())}, {y_test.mean()*100:.2f}%)")

    return (
        X_train, y_train.reshape(-1, 1),
        X_val, y_val.reshape(-1, 1),
        X_test, y_test.reshape(-1, 1),
    )


# 2. MLP dari nol (NumPy murni)
class MLPFraudDetector:
    def __init__(self, input_dim: int, hidden_layers: list, seed: int = 42):
        np.random.seed(seed)
        dims = [input_dim] + hidden_layers + [1]
        self.W = []
        self.b = []
        self.vW = []
        self.vb = []

        # He initialization untuk ReLU (hidden) & Xavier untuk Sigmoid (output)
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / dims[i]) if i < len(dims) - 2 else np.sqrt(1.0 / dims[i])
            self.W.append(np.random.randn(dims[i], dims[i + 1]) * scale)
            self.b.append(np.zeros((1, dims[i + 1])))
            self.vW.append(np.zeros((dims[i], dims[i + 1])))
            self.vb.append(np.zeros((1, dims[i + 1])))

    @staticmethod
    def relu(z):
        return np.maximum(0.0, z)

    @staticmethod
    def relu_deriv(z):
        return (z > 0.0).astype(np.float64)

    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def forward(self, X):
        activations = [X]
        zs = []
        a = X
        for i in range(len(self.W) - 1):
            z = a @ self.W[i] + self.b[i]
            zs.append(z)
            a = self.relu(z)
            activations.append(a)
        z_out = a @ self.W[-1] + self.b[-1]
        zs.append(z_out)
        a_out = self.sigmoid(z_out)
        activations.append(a_out)
        return a_out, zs, activations

    def compute_loss(self, y_true, y_pred, pos_weight=1.0):
        eps = 1e-8
        y_pred = np.clip(y_pred, eps, 1.0 - eps)
        loss = -(pos_weight * y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))
        return float(np.mean(loss))

    def backward(self, y_true, zs, activations, pos_weight=1.0):
        m = y_true.shape[0]
        y_pred = activations[-1]
        dz = (y_pred * (1.0 - y_true + pos_weight * y_true) - pos_weight * y_true) / m

        dW = [None] * len(self.W)
        db = [None] * len(self.b)

        for i in reversed(range(len(self.W))):
            dW[i] = activations[i].T @ dz
            db[i] = np.sum(dz, axis=0, keepdims=True)
            if i > 0:
                da = dz @ self.W[i].T
                dz = da * self.relu_deriv(zs[i - 1])

        return dW, db

    def step_sgd_momentum(self, dW, db, lr: float, beta: float):
        for i in range(len(self.W)):
            self.vW[i] = beta * self.vW[i] - lr * dW[i]
            self.vb[i] = beta * self.vb[i] - lr * db[i]
            self.W[i] += self.vW[i]
            self.b[i] += self.vb[i]


# 3. Gradient checking numerik
def gradient_checking(model: MLPFraudDetector, X_sample, y_sample, pos_weight: float, eps: float = 1e-5):
    print("\n=== GRADIENT CHECKING NUMERIK ===")
    _, zs, activations = model.forward(X_sample)
    dW_ana, _ = model.backward(y_sample, zs, activations, pos_weight=pos_weight)

    diffs = []
    for layer_idx in range(len(model.W)):
        rows, cols = model.W[layer_idx].shape
        for r, c in [(0, 0), (rows // 2, cols // 2), (rows - 1, cols - 1)]:
            orig = model.W[layer_idx][r, c]

            model.W[layer_idx][r, c] = orig + eps
            y_plus, _, _ = model.forward(X_sample)
            loss_plus = model.compute_loss(y_sample, y_plus, pos_weight=pos_weight)

            model.W[layer_idx][r, c] = orig - eps
            y_minus, _, _ = model.forward(X_sample)
            loss_minus = model.compute_loss(y_sample, y_minus, pos_weight=pos_weight)

            model.W[layer_idx][r, c] = orig

            grad_num = (loss_plus - loss_minus) / (2.0 * eps)
            grad_ana = dW_ana[layer_idx][r, c]
            rel_err = abs(grad_ana - grad_num) / max(1e-8, abs(grad_ana) + abs(grad_num))
            diffs.append(rel_err)
            print(f"Layer {layer_idx+1} W[{r},{c}] -> Analitik: {grad_ana:.6e} | Numerik: {grad_num:.6e} | RelErr: {rel_err:.2e}")

    max_err = max(diffs)
    print(f"Max Relative Error: {max_err:.2e} ({'LULUS' if max_err < 1e-5 else 'PERIKSA'})\n")
    return float(max_err)


def find_best_threshold(y_true, y_prob):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * (precisions[:-1] * recalls[:-1]) / np.maximum(1e-8, precisions[:-1] + recalls[:-1])
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def train_and_evaluate(name: str, beta: float, X_train, y_train, X_val, y_val, X_test, y_test):
    n_pos = float(np.sum(y_train == 1.0))
    n_neg = float(np.sum(y_train == 0.0))
    pos_weight = n_neg / max(1.0, n_pos)

    model = MLPFraudDetector(X_train.shape[1], HIDDEN_LAYERS, seed=SEED)

    grad_err = None
    if name == "dengan_momentum":
        grad_err = gradient_checking(model, X_train[:16], y_train[:16], pos_weight=pos_weight)

    train_losses = []
    val_losses = []
    n_samples = X_train.shape[0]
    rng = np.random.default_rng(SEED)

    for epoch in range(1, MAX_EPOCHS + 1):
        idx = rng.permutation(n_samples)
        X_shuf, y_shuf = X_train[idx], y_train[idx]

        for start in range(0, n_samples, BATCH_SIZE):
            xb = X_shuf[start:start + BATCH_SIZE]
            yb = y_shuf[start:start + BATCH_SIZE]
            _, zs, activations = model.forward(xb)
            dW, db = model.backward(yb, zs, activations, pos_weight=pos_weight)
            model.step_sgd_momentum(dW, db, lr=LR, beta=beta)

        y_train_prob, _, _ = model.forward(X_train)
        y_val_prob, _, _ = model.forward(X_val)
        tr_loss = model.compute_loss(y_train, y_train_prob, pos_weight=pos_weight)
        vl_loss = model.compute_loss(y_val, y_val_prob, pos_weight=pos_weight)
        train_losses.append(tr_loss)
        val_losses.append(vl_loss)

        if epoch == 1 or epoch % 20 == 0 or epoch == MAX_EPOCHS:
            print(f"[{name} | beta={beta}] Epoch {epoch:3d}/{MAX_EPOCHS} | Train Loss: {tr_loss:.4f} | Val Loss: {vl_loss:.4f}")

    y_val_prob, _, _ = model.forward(X_val)
    best_thresh, best_val_f1 = find_best_threshold(y_val.ravel(), y_val_prob.ravel())

    y_test_prob, _, _ = model.forward(X_test)
    y_test_pred = (y_test_prob.ravel() >= best_thresh).astype(int)
    y_test_true = y_test.ravel().astype(int)

    cm = confusion_matrix(y_test_true, y_test_pred)
    prec = precision_score(y_test_true, y_test_pred, zero_division=0)
    rec = recall_score(y_test_true, y_test_pred, zero_division=0)
    f1 = f1_score(y_test_true, y_test_pred, zero_division=0)
    pr_auc = average_precision_score(y_test_true, y_test_prob.ravel())

    metrics = {
        "eksperimen": name,
        "beta": beta,
        "pos_weight": round(pos_weight, 4),
        "best_threshold_val": round(best_thresh, 4),
        "best_f1_val": round(best_val_f1, 4),
        "test_precision": round(float(prec), 4),
        "test_recall": round(float(rec), 4),
        "test_f1": round(float(f1), 4),
        "test_pr_auc": round(float(pr_auc), 4),
        "confusion_matrix": cm.tolist(),
        "grad_check_max_rel_err": grad_err,
        "final_train_loss": round(train_losses[-1], 4),
        "final_val_loss": round(val_losses[-1], 4),
    }

    print(f"\n--- HASIL TEST ({name}, beta={beta}) ---")
    print(f"Ambang terbaik (Val) : {best_thresh:.4f} (F1 Val: {best_val_f1:.4f})")
    print(f"Precision            : {prec:.4f}")
    print(f"Recall               : {rec:.4f}")
    print(f"F1-Score             : {f1:.4f}")
    print(f"PR-AUC               : {pr_auc:.4f}")
    print(f"Confusion Matrix     :\n{cm}\n")

    return metrics, train_losses, val_losses


def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_preprocess(DATA_PATH, seed=SEED)

    metrics_mom, tr_mom, vl_mom = train_and_evaluate(
        "dengan_momentum", BETA_MAIN, X_train, y_train, X_val, y_val, X_test, y_test
    )
    metrics_no, tr_no, vl_no = train_and_evaluate(
        "tanpa_momentum", 0.0, X_train, y_train, X_val, y_val, X_test, y_test
    )

    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump({"dengan_momentum": metrics_mom, "tanpa_momentum": metrics_no}, f, indent=2)

    plt.figure(figsize=(8.2, 4.8), dpi=150)
    ep = range(1, MAX_EPOCHS + 1)
    plt.plot(ep, tr_mom, label="Train Loss (β=0.8)", color="#1D4ED8", linewidth=2)
    plt.plot(ep, vl_mom, label="Val Loss (β=0.8)", color="#60A5FA", linewidth=2, linestyle="--")
    plt.plot(ep, tr_no, label="Train Loss (β=0.0)", color="#DC2626", linewidth=2)
    plt.plot(ep, vl_no, label="Val Loss (β=0.0)", color="#F87171", linewidth=2, linestyle="--")
    plt.title("Perbandingan Loss Latih & Validasi (MLP 24-12, ReLU, η=0.03)")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted Binary Cross-Entropy Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=150)
    plt.close()

    print(f"[SELESAI] Semua hasil tersimpan di folder '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()