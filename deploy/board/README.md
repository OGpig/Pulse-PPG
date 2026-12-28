# deploy/board · 板端脚本

平台：创龙 TL3576-MiniEVM（RK3576，4×A72 + 4×A53，6 TOPS NPU），Buildroot，`rknnlite 2.3.0` / `librknnrt 2.3.0` / driver `0.9.8`。
板上原始目录为 `/userdata/pulseppg_npu/`（脚本与 `results/` 一一对应）。

## 依赖

```bash
# rknn_toolkit_lite2（aarch64 wheel，随板子交付）：
pip3 install rknn_toolkit_lite2-2.3.0-cp311-aarch64.whl
# 其余：numpy、onnxruntime（仅 CPU 基线脚本需要）
export LD_LIBRARY_PATH=/userdata/pulseppg_npu/lib:$LD_LIBRARY_PATH   # librknnrt.so 所在目录
```

## 脚本

| 脚本 | 作用 | 输出 |
|---|---|---|
| `board_bench.py` | 单模型基准：cold start、首帧、100 次延迟分布、吞吐、余弦、RSS、NPU load、温度 | `res_*.json` |
| `board_e2e.py` | 原始 500 点窗口 → z-score → NPU → 3 个探针 → 预测；报三段耗时与 MAE | `e2e_result.json` |
| `board_freq_scan.py` | NPU 频点 300~700 MHz 逐档测均值/p50/p95，再跑 615 窗长跑 | `freq_scan.json` |
| `board_cpu_bench.py` | 同板 onnxruntime CPU 基线（fp32 ONNX，1/4/8 线程） | `cpu_bench.json` |
| `ort_eval.py` | 同板 CPU 上 fp32 ONNX 与 QDQ int8 ONNX 的精度 / 延迟 | `ort_eval.json` |
| `dump_emb.py` | 把一个模型的输出嵌入存成 `.npy`（辅助排查） | `emb_*.npy` |

## 运行示例

```bash
cd /userdata/pulseppg_npu

python3 board_bench.py --model q_chan_cn.rknn --norm zscore --reps 100 --out res_q_chan_cn.json
python3 board_bench.py --model encoder_rk3576.rknn --norm none --reps 100 --out res_encoder_rk3576.json
python3 board_e2e.py --reps 0 --out e2e_result.json        # reps=0 表示跑完 123 个测试窗
python3 board_freq_scan.py
python3 board_cpu_bench.py --model encoder_fp32.onnx --data full_windows.npz --key x --layout 3d \
                           --threads 1,4,8 --reps 30 --out cpu_bench.json
python3 ort_eval.py
```

## 参数说明

- `--norm`：`none` 表示直接喂原始窗口（配合"图内归一化"的模型）；`zscore` 表示先做逐窗 z-score（配合 nonorm 模型）。
  **选错这一项会得到明显偏低的余弦**（如 fp16 模型喂原始窗口只有 0.777）。
- `--reps` / `--warmup`：延迟统计的样本数与预热次数；`board_bench.py` 默认 100 / 20。
- `--core`：`auto / 0 / 1 / 0_1`，默认 `auto`，实测落在 Core0。
- `board_e2e.py --reps 30` 只跑前 30 个测试窗，得到的 MAE 偏差很大（`e2e_recheck.json` 即此用途），不要当主结果。

## 需要的输入数据（来自 `results/artifacts/`）

`test_vectors.npz`（100 窗评测向量，含 `x / xnorm / emb`）、`full_windows.npz`（615 窗，含 `x / xnorm / emb_fp32`）、
`full_split.npy`（train/val/test 标记）、`y_{hr,sysbp,diasbp}.npy`（标签）、`probe_{hr,sysbp,diasbp}.npz`（探针系数与标准化参数）。
