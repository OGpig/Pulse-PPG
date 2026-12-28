"""Fit heart-rate and blood-pressure heads on the frozen Pulse-PPG encoder."""

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler

from model.ResNet1D_Net import Net

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "model" / "heads"

TASKS = {
    "hr": "y_hr.npy",
    "sysbp": "y_sysbp.npy",
    "diasbp": "y_diasbp.npy",
}


def load_encoder(device: torch.device) -> torch.nn.Module:
    net = Net(
        in_channels=1,
        base_filters=128,
        kernel_size=11,
        stride=2,
        groups=1,
        n_block=12,
        finalpool="max",
    )
    checkpoint = torch.load(ROOT / "model" / "checkpoint_best.pkl", map_location="cpu", weights_only=False)
    net.load_state_dict(checkpoint["net"])
    net.to(device)
    net.eval()
    return net


def embed(net: torch.nn.Module, waves: np.ndarray, device: torch.device) -> np.ndarray:
    features = []
    batch_size = 16
    with torch.no_grad():
        for start in range(0, len(waves), batch_size):
            batch = torch.from_numpy(waves[start : start + batch_size]).to(device)
            features.append(net(batch).cpu().numpy())
    return np.concatenate(features)


def fit_head(train_x: np.ndarray, train_y: np.ndarray):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(train_x)
    search = GridSearchCV(
        Ridge(),
        param_grid={"alpha": [0.1, 1.0, 10.0, 100.0], "solver": ["auto", "cholesky", "sparse_cg"]},
        cv=4,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
    )
    search.fit(scaled, train_y)
    return scaler, search


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)
    net = load_encoder(device)

    features = {}
    labels = {}
    for split in ("train", "val", "test"):
        waves = np.load(DATA / f"{split}_X_ppg_50Hz.npy").astype(np.float32)
        print(split, waves.shape)
        features[split] = embed(net, waves, device)
        labels[split] = {name: np.load(DATA / f"{split}_{filename}") for name, filename in TASKS.items()}

    train_x = np.concatenate([features["train"], features["val"]])
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, filename in TASKS.items():
        train_y = np.concatenate([labels["train"][name], labels["val"][name]])
        test_y = labels["test"][name]
        scaler, search = fit_head(train_x, train_y)
        pred = search.predict(scaler.transform(features["test"]))
        mae = float(mean_absolute_error(test_y, pred))
        mse = float(mean_squared_error(test_y, pred))
        r2 = float(r2_score(test_y, pred))
        results[name] = {"mae": mae, "mse": mse, "r2": r2, "alpha": search.best_params_["alpha"]}
        joblib.dump({"scaler": scaler, "model": search.best_estimator_}, OUT / f"{name}.joblib")
        print(f"{name}: MAE={mae:.3f} MSE={mse:.3f} R2={r2:.3f} alpha={search.best_params_['alpha']}")

    (OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
