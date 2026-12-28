"""Local demo: upload one PPG csv, draw it, return heart rate and blood pressure."""

from pathlib import Path

import joblib
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from train_heads import embed, load_encoder

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NET = load_encoder(DEVICE)
HEADS = {
    name: joblib.load(ROOT / "model" / "heads" / f"{name}.joblib")
    for name in ("hr", "sysbp", "diasbp")
}

app = FastAPI()


def predict_wave(wave: np.ndarray, filename: str) -> dict:
    if wave.ndim != 1 or wave.shape[0] != 500:
        raise HTTPException(status_code=400, detail="请上传采样率为 50 Hz、时长 10 秒的单列脉搏波，共 500 个采样点。")
    features = embed(NET, wave.astype(np.float32)[None, None, :], DEVICE)
    predicted = {}
    for name, head in HEADS.items():
        predicted[name] = round(float(head["model"].predict(head["scaler"].transform(features))[0]), 1)
    return {"filename": filename, "samples": wave.astype(float).tolist(), "predicted": predicted}


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/vue.global.prod.js")
def vue_script():
    return FileResponse(ROOT / "web" / "vue.global.prod.js")


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    text = (await file.read()).decode("utf-8", errors="ignore")
    try:
        wave = np.loadtxt(text.splitlines(), dtype=np.float64)
    except ValueError as error:
        raise HTTPException(status_code=400, detail="文件内容应为单列数值。") from error
    return predict_wave(wave, Path(file.filename or "upload.csv").name)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
