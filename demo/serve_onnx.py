"""本地演示服务（ONNX Runtime 版）。

与原版 server.py 的页面、接口、返回结构完全一致，只把编码器从 torch 换成
model/onnx/encoder_int8_static.onnx（同一份权重的 int8 静态量化导出），
因此不依赖 torch 与 checkpoint_best.pkl 也能把页面跑起来。

启动：
    python serve_onnx.py                 # 默认 0.0.0.0:8000
    python serve_onnx.py --port 8000 --host 127.0.0.1
"""

import argparse
import warnings
from pathlib import Path

from email.parser import BytesParser
from email.policy import default as email_policy

import joblib
import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "model" / "onnx" / "encoder_int8_static.onnx"
NAMES = ("hr", "sysbp", "diasbp")

_session = ort.InferenceSession(
    str(MODEL),
    ort.SessionOptions(),
    providers=["CPUExecutionProvider"],
)
_input = _session.get_inputs()[0].name
_heads = {
    name: joblib.load(ROOT / "model" / "heads" / f"{name}.joblib") for name in NAMES
}


def embed(wave: np.ndarray) -> np.ndarray:
    """与 torch 版一致：先做一次逐窗 z-score，再进网络。"""
    x = (wave - wave.mean()) / np.sqrt(wave.var() + 1e-5)
    out = _session.run(None, {_input: x.astype(np.float32)[None, None, :]})[0]
    return np.asarray(out, dtype=np.float32)


def predict_wave(wave: np.ndarray, filename: str) -> dict:
    if wave.ndim != 1 or wave.shape[0] != 500:
        raise HTTPException(
            status_code=400,
            detail="请上传采样率为 50 Hz、时长 10 秒的单列脉搏波，共 500 个采样点。",
        )
    features = embed(wave.astype(np.float32))
    predicted = {}
    for name in NAMES:
        head = _heads[name]
        value = head["model"].predict(head["scaler"].transform(features))[0]
        predicted[name] = round(float(value), 1)
    return {"filename": filename, "samples": wave.astype(float).tolist(), "predicted": predicted}


app = FastAPI()


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/vue.global.prod.js")
def vue_script():
    return FileResponse(ROOT / "web" / "vue.global.prod.js")


def read_upload(body: bytes, content_type: str):
    """手写 multipart 解析，避免依赖 python-multipart。"""
    if "multipart/form-data" in content_type:
        raw = b"Content-Type: " + content_type.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
        message = BytesParser(policy=email_policy).parsebytes(raw)
        for part in message.iter_parts():
            data = part.get_payload(decode=True)
            if data is not None:
                return part.get_filename() or "upload.csv", data
        raise HTTPException(status_code=400, detail="未找到上传的文件。")
    return "upload.csv", body


@app.post("/api/predict")
async def predict(request: Request):
    body = await request.body()
    filename, data = read_upload(body, request.headers.get("content-type", ""))
    text = data.decode("utf-8", errors="ignore")
    try:
        wave = np.loadtxt(text.splitlines(), dtype=np.float64)
    except ValueError as error:
        raise HTTPException(status_code=400, detail="文件内容应为单列数值。") from error
    return predict_wave(wave, Path(filename).name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"[serve] encoder={MODEL.name}  http://127.0.0.1:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
