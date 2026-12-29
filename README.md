# Pulse-PPG on RK3576：端侧量化部署与演示系统

把一篇 IMWUT 2025 的 PPG 基础模型 **Pulse-PPG** 从论文搬到一块 6 TOPS 的 RK3576 开发板上：
量出它的真实延迟、精度代价与任务误差，并做成一个上传波形、当场给出心率 / 收缩压 / 舒张压的本地系统。

> 课程项目 · 普适计算与边缘计算 · 2026
> 原论文：[Pulse-PPG: An Open-Source Field-Trained PPG Foundation Model for Wearable Applications across Lab and Field Settings](https://doi.org/10.1145/3749494)，IMWUT 9(3), 2025
> 作者仓库：[maxxu05/pulseppg](https://github.com/maxxu05/pulseppg)（我们使用的权重来自这里，未做任何修改）

---

## 一句话说清我们做了什么

论文把 2850 万参数的编码器在 120 人 × 100 天的野外 PPG 上预训练好，靠"冻结编码器 + 线性探针"在 11 个任务上评了分；
但整个评测都在服务器 GPU 上完成。作者在 8.5 节 *Deployment Feasibility* 明确写道：

> "This work does not present methods for such translation. […] the models need to be adapted for running on battery-powered, resource-constrained wearables."

我们补的就是这段话里的"translation"：

| | 原作者（论文） | 我们 |
|---|---|---|
| 目标 | 训练一个可迁移的表征 | 让这个表征**能在端侧跑起来、并且能被用** |
| 权重 | L40S 训练 5 天，2850 万参数 | **完全复用，一个参数不改** |
| 输入 | 4 分钟 / 50 Hz 原始窗口 | 10 秒 / 500 点（复用其全局最大池化） |
| 输出 | 512 维嵌入（下游另接线性探针） | 直接给出心率 / 收缩压 / 舒张压三个读数 |
| 算力 | 服务器 GPU | RK3576 NPU 单核 700 MHz |
| 指标 | 11 个任务的平均 F1 / MAE | **7.09 ms/窗 · 141 窗/秒 · 余弦 0.960 · MAE 4.74 / 14.40 / 9.43** |
| 交付 | 权重 + 训练与评测代码 | RKNN 模型 + 板端脚本 + 可现场演示的系统 |

对应两条工作线：

- **工作一 · 量化与 NPU 部署** → `deploy/`、`results/`：PyTorch → ONNX → RKNN int8，上板实测精度、延迟、频率、温度、端到端误差；
- **工作二 · 端到端演示系统** → `demo/`：上传一段脉搏波，画出波形并给出三个读数（FastAPI + Vue，零外网依赖）。

---

## 核心结果（全部板端实测）

| 指标 | 数值 | 说明 |
|---|---|---|
| 单窗延迟 | **7.09 / 7.15 ms**（均值，p50 6.91 / 6.99，p99 8.37 / 8.48） | 100 次推理、预热 20 次，单核 NPU 700 MHz |
| 吞吐 | **141 窗/秒** | 背靠背 |
| 相对板内 CPU | **39.6×**（单线程 280.7 ms） | 同板 onnxruntime fp32 |
| 模型体积 | 342 MB → **49.3 MB**（int8） | 109 MB ONNX → RKNN int8，逐通道量化 |
| 嵌入余弦 | **0.960**（同源不量化参照 0.975） | 对齐校准后，量化净损失约 1.5 个点 |
| 端到端 | **7.65 ms/窗**（预处理 0.35 + NPU 7.17 + 探针 0.13），130.7 窗/秒 | n=123 测试窗 |
| 任务误差 MAE | 心率 **4.74** bpm / 收缩压 **14.40** mmHg / 舒张压 **9.43** mmHg | 对比 PC fp32：5.25 / 15.23 / 9.52 |
| 资源与热 | RSS 144 MB，NPU Core0 80%，NPU 46.2 ℃ | 615 窗长跑 7.23 ms，温度仅爬 1 ℃ |

> 完整的表（含每个配置的 cos P5 / 最低值 / 相对 L2、CPU 1/4/8 线程、QDQ 路线、频率扫描）见
> [`results/summary.md`](results/summary.md)，口径与解读见 [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md)。

### 最值得说的一个发现：掉 13 个点不是量化的问题，是校准集

把归一化从图里挪到板端之后，第一版量化出来的余弦只有 **0.8250**，看起来像"这个模型压不得"。但同一张图、同一套算法和粒度，
只把校准集从**未归一化的原始窗口**换成**按推理同款 z-score 处理过的窗口**，余弦回到 **0.9602**：

| 对照组（只改校准集） | 校准集 | 余弦 |
|---|---|---:|
| `q_chan_normal.rknn` | 原始窗口 200 条 | 0.8250 |
| `q_chan_cn.rknn` ★ | 逐窗 z-score 后 200 条 | **0.9602** |

机理：归一化外移后，送进网络的数已经零均值、单位方差，而量化器仍按原始 PPG 的幅值范围（标准差约 1.07、峰值可达 8~10）去定每层 scale，
大量激活落在饱和区。同口径下换算法只能补一半（`mmse` 0.9460），逐张量更差（0.7770）——**先把校准集对齐，再挑算法**。
同配置两次独立构建得到逐位相同的余弦（0.8250 / 0.9602 各两次），说明差异不是噪声。

### 三条执行路线（同一块板）

| 路线 | 延迟 | 相对 NPU | 余弦 |
|---|---:|---:|---:|
| CPU · ONNX fp32 · 1 / 4 / 8 线程 | 280.7 / 147.7 / 185.1 ms | 39.6× / 20.8× / 26.1× | 0.975 |
| CPU · ONNX QDQ int8 · 4 线程 | 62.5 ms | 8.8× | **0.992** |
| **NPU · RKNN int8 · 单核** | **7.15 ms** | 1.0× | 0.960 |

8 线程比 4 线程慢（4×A72 + 4×A53 的大小核混跑与带宽争用）；QDQ 精度最高但只能跑 CPU，慢 8.8 倍。
我们用 3 个余弦点换了 8.8 倍延迟，而这三个点**没有传导到任务误差**（MAE 三项均未变差，见上表）。

---

## 系统演示（工作二）

<p align="center"><img src="docs/images/board.jpg" width="560" alt="TL3576-MiniEVM (RK3576)"></p>

本地 Web 系统：上传一段 10 秒 / 50 Hz / 500 点的单列脉搏波 CSV → 页面画出波形 → 给出心率、收缩压、舒张压。
页面用 Vue 本地文件、不拉 CDN；模型与数据都在目录内，装完依赖即可离线运行。

```bash
cd demo

# 方式 A：torch 原版（与论文权重逐位一致，推荐演示用）
python server.py                       # 打开 http://127.0.0.1:8000

# 方式 B：onnxruntime 轻量版（没装 torch 时用，同一个 int8 ONNX 编码器）
python serve_onnx.py --host 127.0.0.1 --port 8000
```

实测读数（`demo/predict.py` / `serve_onnx.py` 直接跑出来的）：

| 输入 | 说明 | torch 原版 | ONNX 轻量版 |
|---|---|---|---|
| `demo/data/demo/demo_8.csv` | 演示波形（无标注） | 76.4 / 113.6 / 64.8 | 76.6 / 110.2 / 64.4 |
| `demo/data/waveforms/0231_2.csv` | 真实标注，真值 60 / 122 / 69 | 58.9 / 121.7 / 68.2 | 53.4 / 122.8 / 69.3 |
| `demo/data/waveforms/0010_1.csv` | 真实标注，真值 70 / 124 / 62 | 69.7 / 124.1 / 74.2 | 66.6 / 130.6 / 76.0 |

- `demo/data/demo/*.csv` 是随机生成、形似 PPG 的演示波形，**没有真值**，不能当精度证据；
- 真实精度以 123 个测试窗的 MAE 为准（心率 4.74 bpm、收缩压 14.40 mmHg、舒张压 9.43 mmHg）；
- 两种方式读数有差，演示与答辩用 torch 原版，轻量版只是没有 torch 时的替代。
- 页面布局与三张数字卡的示意见 `slides/02_pulse-ppg_rk3576_deployment_and_demo.pptx` 第 14 页（按 `web/index.html` 1:1 矢量重绘，数值为实测）。

---

## 两份汇报 PPT

| 文件 | 页数 | 内容 |
|---|---:|---|
| [`slides/01_pulse-ppg_paper_reading.pptx`](slides/01_pulse-ppg_paper_reading.pptx) | 19 | **论文精读**：场域 PPG 的噪声与无标签、两条约束如何推出 MotifDist + RelCon 两阶段、以及"落地设想"（量化上板、线性探测、三个数一起报） |
| [`slides/02_pulse-ppg_rk3576_deployment_and_demo.pptx`](slides/02_pulse-ppg_rk3576_deployment_and_demo.pptx) | 17 | **我们的工作**：结论先行 → 作者的边界 → 部署链路 → 三个工程判断 → 量化精度对照 → 延迟与热 → 三条路线 → 端到端 → 开发板实拍 → 系统架构与界面 → 与原论文对照 → 贡献与边界 |

第一次的"落地设想"，第二次逐条兑现：量化上板、冻结编码器做线性探测、按人划分训练/测试、延迟/内存/误差三个数一起报。

---

## 仓库导览

```
.
├── README.md                     ← 本文件
├── docs/
│   ├── 说明文档.md               ← 课程提交说明：摘要、系统设计、实验、创新点、分工
│   ├── TECHNICAL_REPORT.md       ← 技术报告：方法、数据、口径、复现步骤、局限
│   ├── figures/                  ← 架构图与两张结果图（SVG）
│   └── images/board.jpg
├── slides/                       ← 两次课程汇报的 PPT
├── deploy/
│   ├── vm/                       ← x86 转换端：RKNN 转换、量化扫描、校准集重建
│   └── board/                    ← 板端脚本：精度/延迟、端到端、频率扫描、CPU 基线
├── results/
│   ├── summary.md                ← 四张汇总表（由 make_summary.py 从 JSON 生成）
│   ├── board/*.json              ← 全部板端原始结果
│   └── artifacts/                ← 评测向量、615 窗数据集、切分、探针系数、标签
└── demo/                         ← 演示系统：FastAPI + Vue + 任务头 + 数据（见 demo/README.md）
```

各目录的详细说明：`deploy/README.md`、`deploy/board/README.md`、`results/README.md`、`demo/README.md`。

---

## 复现（最短路径）

```bash
# 1. 只跑演示系统（不需要开发板、不需要 torch）
cd demo && pip install -r requirements.txt && python serve_onnx.py

# 2. 在开发板上复测（需要 rknnlite 2.3.x 与 rknn 模型文件）
python3 board_bench.py --model q_chan_cn.rknn --norm zscore --reps 100 --out res_q_chan_cn.json
python3 board_e2e.py
python3 board_freq_scan.py
```

重新量化需要在 x86 上用 RKNN-Toolkit2，并自备 `encoder_npu_nonorm.onnx`（109 MB，超过 GitHub 单文件限制，未入库）
与校准集；`deploy/vm/make_calib.py` 可按同一规则重建校准集。完整步骤与注意事项见技术报告 §9。

**未入库的大文件**：`checkpoint_best.pkl`（342 MB，来自作者仓库）、各 `.rknn`（49~58 MB）、`encoder_npu_nonorm.onnx`（109 MB）。
`demo/model/onnx/encoder_int8_static.onnx`（29 MB）已入库，用于让演示系统在没有 torch 的机器上也能跑。

---

## 数据与出处

- 编码器权重：作者仓库 [maxxu05/pulseppg](https://github.com/maxxu05/pulseppg)，本项目只使用、未改动；
- 带标注的波形与探针：**PPG-BP**（Liang et al., *Scientific Data* 2018，219 名受试者、指尖 PPG 1000 Hz），
  按受试者切分 369 / 123 / 123；处理流程与细节见 `demo/README.md`；
- 预训练数据（MOODS 野外 PPG）与论文全部下游数据集不在本仓库中，也不在本次工作范围内。

## 局限

1. 只覆盖心率 / 收缩压 / 舒张压三个回归任务，论文的分类头（压力、活动）没有移植；
2. 单一 SoC、单核运行，未测功耗与续航；6 TOPS 的开发板不等于"电池供电的可穿戴"；
3. 探针在 PPG-BP 上拟合，收缩压 R² 0.177、舒张压 R² 0.086，绝对误差仍是十几 mmHg；
4. 输入只验证到 10 秒窗口，论文的 4 分钟窗在端侧只给了估算；
5. torch 原版与 ONNX 轻量版读数有差（上表），目前以 torch 版为准。

---

## 小组成员与分工

| 成员 | 分工 | 占比 |
|---|---|---:|
| 赵晨阳 | 论文研读与方法梳理、实验方案设计、两次汇报 PPT 与现场讲解、说明文档统稿 | 25% |
| 胡翔越 | PyTorch→ONNX 导出与图改写、RKNN 量化、校准集与配置扫描 | 25% |
| 陈正曜 | 板端性能基准（延迟/频率/温度）、端到端评测脚本、结果整理 | 25% |
| 吴新雄 | 演示系统（FastAPI + Vue，双运行时）、探针训练与数据切分、系统展示现场演示 | 25% |

详见 [`docs/说明文档.md`](docs/说明文档.md)。

---

## English TL;DR

We port the Pulse-PPG encoder (IMWUT 2025) to an RK3576 SoC **without touching a single weight**:
PyTorch (342 MB) → ONNX (109 MB) → RKNN int8 (49.3 MB), calibrated on 200 z-scored windows.
On the board the encoder runs in **7.09–7.15 ms per 10 s window** (~141 windows/s, 39.6× faster than single-thread
CPU on the same SoC) and keeps a mean cosine of **0.960** to the fp32 reference (1.5 points below the unquantized
fp16 path). The key engineering finding: after moving instance normalization out of the graph, **the calibration set
must be normalized the same way as the inference input** — otherwise cosine drops from 0.960 to 0.825.
End-to-end (preprocess + NPU + three ridge probes) the system runs in **7.65 ms/window** with MAE
4.74 bpm / 14.40 / 9.43 mmHg (HR / SBP / DBP) on 123 held-out PPG-BP windows — no degradation vs. the fp32 model.
A local FastAPI + Vue demo turns a 500-sample waveform into the three readings; see `demo/`.
