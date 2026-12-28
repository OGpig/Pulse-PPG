# deploy/ · 转换端与板端脚本

```
deploy/
├── vm/        x86 转换端（RKNN-Toolkit2 2.3.2，conda 环境 RKNN-Toolkit2）
│   ├── convert_rknn.py      单个 ONNX → RKNN（只 build + export，不做模拟器评测）
│   ├── rknn_sweep.py        量化算法 / 粒度扫描（模拟器版，早期排查用）
│   ├── make_calib.py        从训练切分重建两套校准集
│   ├── calib/               200 个原始窗口 *.npy + dataset.txt
│   └── calib_norm/          200 个逐窗 z-score 窗口 *.npy + dataset.txt
└── board/    板端（RK3576，rknnlite 2.3.0）
    ├── README.md
    ├── board_bench.py       单模型：延迟分布 / 首帧 / 加载 / RSS / 温度 / 余弦
    ├── board_e2e.py         端到端：z-score + NPU + 三个探针，报 MAE
    ├── board_freq_scan.py   NPU 频率扫描 + 615 窗长跑
    ├── board_cpu_bench.py   同板 CPU（onnxruntime）基线，1/4/8 线程
    ├── ort_eval.py          fp32 vs QDQ int8 的 CPU 精度与延迟
    └── dump_emb.py          导出嵌入（辅助）
```

## 转换端怎么用

```bash
conda activate RKNN-Toolkit2          # rknn-toolkit2 2.3.2
cd deploy/vm

# 若还没准备校准集（仓库里已带两份，可直接用）
python make_calib.py --windows ../../results/artifacts/full_windows.npz \
                     --split   ../../results/artifacts/full_split.npy --n 200

# 关键的一次：归一化窗口做校准
python convert_rknn.py --onnx encoder_npu_nonorm.onnx --out q_chan_cn.rknn \
                       --algo normal --method channel --ds calib_norm/dataset.txt

# 对照：原始窗口做校准（余弦会掉到 0.825）
python convert_rknn.py --onnx encoder_npu_nonorm.onnx --out q_chan_normal.rknn \
                       --algo normal --method channel --ds calib/dataset.txt
```

`dataset.txt` 里是相对 `deploy/vm` 的路径（`calib/calib_0000.npy` 这类），所以请在 `deploy/vm` 下执行。

## 需要自备的东西

| 文件 | 来源 | 为什么不在仓库 |
|---|---|---|
| `checkpoint_best.pkl`（342 MB） | 作者仓库 `maxxu05/pulseppg` | 体积超过 GitHub 限制，且属于作者发布物 |
| `encoder_npu_nonorm.onnx`（109 MB） | 由上述权重导出（去掉首层 `InstanceNorm1d`，输入 `(1,1,500)`） | 体积超过 GitHub 单文件 100 MB 限制 |
| `encoder_fp32.onnx`（114 MB） | 未去归一化的导出版，仅用于 CPU 基线对照 | 同上 |
| `*.rknn`（49~58 MB） | 由 `convert_rknn.py` 生成 | 体积大，可按上面的命令重建 |

## 为什么不在 PC 模拟器上评测精度

`rknn-toolkit2` 的模拟器在这张 610 节点的图上单次推理约 30 秒，多次调用会挂起。
所以 `convert_rknn.py` 只做 build + export，所有精度数字都来自真板（`deploy/board/board_bench.py`）。
