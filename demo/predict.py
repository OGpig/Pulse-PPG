"""Predict heart rate and blood pressure for one waveform csv."""

import sys
from pathlib import Path

import joblib
import numpy as np
import torch

from train_heads import embed, load_encoder

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: python predict.py data/waveforms/0002_1.csv")
    wave = np.loadtxt(sys.argv[1], dtype=np.float32)
    if wave.shape != (500,):
        raise SystemExit(f"expected 500 numbers, got shape {wave.shape}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = embed(load_encoder(device), wave[None, None, :], device)
    for name in ("hr", "sysbp", "diasbp"):
        head = joblib.load(ROOT / "model" / "heads" / f"{name}.joblib")
        value = float(head["model"].predict(head["scaler"].transform(features))[0])
        print(f"{name}: {value:.1f}")


if __name__ == "__main__":
    main()
