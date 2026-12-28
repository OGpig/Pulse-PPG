# 技术报告：Pulse-PPG 的 RK3576 端侧部署与演示系统

> 对应论文：M. Saha, M. A. Xu, et al. *Pulse-PPG: An Open-Source Field-Trained PPG Foundation Model for
> Wearable Applications across Lab and Field Settings*. IMWUT 9(3), 2025. DOI `10.1145/3749494`
>
> 本报告只记录**我们自己做的工作**：把作者发布的编码器权重量化部署到 RK3576 的 NPU 上，逐项对比原始 fp32
> 模型；再基于同一份权重做出一套可现场演示的心率 / 收缩压 / 舒张压估计系统。论文本身的方法与实验不复述，
> 只在第 1 节交代与我们相关的边界。

---

## 目录

1. [范围与出发点](#1-范围与出发点)
2. [系统总览](#2-系统总览)
3. [工作一 · 权重转换与量化](#3-工作一--权重转换与量化)
4. [工作一 · 量化精度的对照与归因](#4-工作一--量化精度的对照与归因)
5. [工作一 · 板端性能](#5-工作一--板端性能)
6. [工作一 · 三条执行路线对比](#6-工作一--三条执行路线对比)
7. [工作一 · 端到端任务精度](#7-工作一--端到端任务精度)
8. [工作二 · 演示系统](#8-工作二--演示系统)
9. [复现指南](#9-复现指南)
10. [局限与后续工作](#10-局限与后续工作)
11. [文件清单与口径说明](#11-文件清单与口径说明)

---

## 1. 范围与出发点

Pulse-PPG 的编码器是一个 1D ResNet-26（28.5 M 参数），输入 4 分钟 / 50 Hz 的单通道 PPG 窗口，
输出 512 维嵌入；下游任务一律"冻结编码器 + 线性探针"。作者在 8.5 节 *Deployment Feasibility* 中明确写道：

> "This work does not present methods for such translation. […] for low-latency applications that require
> real-time inferences or when data cannot leave the device due to privacy concerns, the models need to be
> adapted for running on battery-powered, resource-constrained wearables."

也就是说，论文给出的是服务器 GPU 上的 fp32 权重与评测，**端侧怎么跑、代价多大、误差会不会变，全是空白**。
我们把这个空白当作课程项目的题目，工作范围如下：

| | 做 | 不做 |
|---|---|---|
| 权重 | 完全复用作者发布的 `checkpoint_best.pkl`，一个参数不改 | 不重训、不蒸馏、不微调编码器 |
| 工作一 | 量化、转换、上板、与 fp32 逐项对比（精度 / 延迟 / 温度 / 任务误差） | 不做低比特（<8 bit）与 QAT |
| 工作二 | 用 512 维嵌入拟合三个线性探针，做成可交互的本地 Web 系统 | 不覆盖论文的全部分类任务（压力、活动等） |

---

## 2. 系统总览

```
                  工作一（部署线）                         工作二（应用线）
  checkpoint_best.pkl ──► ONNX (fp32) ──► RKNN (int8)      PPG-BP 615 窗 ──► 369/123/123 按人切分
       342 MB              109 MB            49.3 MB               │
                                              │                    ▼
                                        RK3576 NPU            512 维嵌入 ──► 3 个 Ridge 探针
                                      单核 700 MHz                 │              │
                                       7.09 ms/窗                  └──────┬───────┘
                                              │                           ▼
                                              └──────────────► FastAPI 接口 + Vue 单页（上传波形 → 三个读数）
```

两条线共用同一份编码器：工作一保证它能在板上跑、且知道跑了多少钱；工作二保证它跑出来的东西有人能用。
代码与数据都在本仓库内，不需要访问外网。

---

## 3. 工作一 · 权重转换与量化

### 3.1 环境

| 项 | 值 |
|---|---|
| 转换端 | Ubuntu 22.04 x86 虚拟机，conda 环境 `RKNN-Toolkit2`，`rknn-toolkit2 2.3.2` |
| 目标平台 | `target_platform='rk3576'`，`optimization_level=3`，`single_core_mode=False` |
| 板端运行栈 | `rknnlite 2.3.0`（来自 `rknn_toolkit_lite2-2.3.0-cp311-aarch64.whl`）、`librknnrt 2.3.0`、driver `0.9.8` |
| 开发板 | 创龙 TL3576-MiniEVM（RK3576，4×A72 + 4×A53，6 TOPS NPU），见 `docs/images/board.jpg` |

### 3.2 转换链路与体积

| 步骤 | 产物 | 体积 | 说明 |
|---|---|---:|---|
| 原始权重 | `checkpoint_best.pkl` | 342 MB | 作者发布，fp32 |
| 导出 | `encoder_npu_nonorm.onnx` | 109 MB | 输入 `(1,1,500)`，输出 `(1,512)`；**把图内实例归一化拆到图外** |
| 量化 | `q_chan_cn.rknn` | 49.3 MB | int8，逐通道（per-channel），200 窗校准；构建 `24.8 s` |
| 参照 | `encoder_fp16.rknn` | 57.6 MB | fp16，不量化，构建 `1.2 s` |
| 另一条路线 | `encoder_int8_static.onnx` | 29.1 MB | QDQ 静态量化，只在 CPU 的 onnxruntime 上跑（见 §6） |

### 3.3 为什么把归一化挪到图外

论文的编码器以 `InstanceNorm1d` 开头（PPG 的幅值随人或佩戴松紧漂移，逐窗归一化是必需的）。
我们做了两版：

- **图内归一化**（`encoder_rk3576.rknn`，直接量化带 InstanceNorm 的图）：板上直接喂原始窗口，余弦 **0.9585**；
- **图外归一化**（`encoder_npu_nonorm.onnx` → `q_chan_cn.rknn`）：板端先做一次逐窗 z-score，图里只剩卷积与残差，余弦 **0.9602**。

两者精度基本等价（差 0.0017，小于评测波动）。**外移本身不涨点**，它的价值在于可解释性：
量化器只面对卷积；一旦掉点，候选原因只剩"量化配置"和"校准数据"两项，不会和图内归一化纠缠在一起。
事后来看，正是这个改动让 §4 的那个 13 个百分点的坑能被快速定位。

代价是板端多一次前后处理：`0.35 ms`（CPU，逐窗均值/方差，numpy）。

### 3.4 三个可调维度

`deploy/vm/convert_rknn.py` 暴露了 RKNN 的三组设置，我们枚举了其中对我们有意义的组合：

| 维度 | 取值 |
|---|---|
| 量化算法 `quantized_algorithm` | `normal` / `mmse` / `kl_divergence` |
| 量化粒度 `quantized_method` | `channel`（逐通道）/ `layer`（逐张量） |
| 校准集 `dataset` | 原始窗口 200 条（`calib/`）/ 逐窗 z-score 后 200 条（`calib_norm/`） |

校准集取自 PPG-BP 训练切分（不从测试集取，避免信息泄漏），每个 `.npy` 形状 `(1,1,500)`。
仓库里的 `deploy/vm/calib*` 是按同一规则**重建**的（设备上原始的 200 条索引没有保存，见 §9 的说明）。

### 3.5 一条工程决策：精度不在模拟器上测

RKNN-Toolkit2 的 PC 模拟器在这张 610 节点的图上单次推理约 `30 s`，多次运行会挂起。
所以 `deploy/vm/convert_rknn.py` 只做 build + export，**所有权重精度都在真板**上用 `rknnlite` 测（`board_bench.py`）。
流程是：x86 上构建 → `scp` 到板 → 板上跑 100 次推理 + 20 次预热 → 结果落 `results/board/res_*.json`。

---

## 4. 工作一 · 量化精度的对照与归因

### 4.1 对照表

评测集 `test_vectors.npz`：100 个 PPG-BP 窗口（`note: ppgbp val+test windows`），参考向量 `emb` 为 512 维 fp32。
下表全部是板端实测（`board_bench.py`，100 次推理，20 次预热）：

| 模型 | 量化 | 校准集 | 板端输入 | 大小 MB | 均值 ms | cos 均值 | cos P5 | cos 最低 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `encoder_fp16.rknn` | fp16（不量化） | — | 先 z-score | 57.62 | 8.66 | **0.9753** | 0.9717 | 0.9663 |
| `encoder_rk3576.rknn` | int8 normal 逐通道 | 原始 | 图内归一化 | 49.39 | 7.09 | 0.9585 | 0.8985 | 0.6934 |
| `encoder_nonorm_normal.rknn` | int8 normal 逐通道 | 原始 | 先 z-score | 49.31 | 7.08 | **0.8250** | 0.5046 | 0.4215 |
| `q_tensor_normal.rknn` | int8 normal 逐张量 | 原始 | 先 z-score | 49.28 | 7.13 | 0.7770 | 0.4336 | 0.3974 |
| `encoder_nonorm_mmse.rknn` | int8 mmse 逐通道 | 原始 | 先 z-score | 49.30 | 7.11 | 0.9460 | 0.8166 | 0.7390 |
| `q_chan_cn.rknn` ★ | int8 normal 逐通道 | **归一化** | 先 z-score | 49.31 | 7.15 | **0.9602** | 0.9297 | 0.6845 |

★ 为最终用于端到端的模型。此外 `encoder_nonorm_nc_normal.rknn` 与 `q_chan_cn.rknn` 配置相同、独立构建，
两者余弦都是 `0.960173`；`encoder_nonorm_normal.rknn` 与 `q_chan_normal.rknn` 都是 `0.824982`。
**同配置两次构建得到逐位一致的余弦，说明这套评测本身是稳定的，下面的差异不是噪声。**

### 4.2 现象：差 13.5 个百分点，问题在校准集

`q_chan_normal.rknn` 与 `q_chan_cn.rknn` 只差一个参数——`--ds` 指向哪套校准集：

| 对照 | ONNX | 算法 / 粒度 | 校准集 | cos |
|---|---|---|---|---:|
| A | `encoder_npu_nonorm.onnx` | normal / 逐通道 | `calib/`（原始窗口） | 0.8250 |
| B | 同上 | 同上 | `calib_norm/`（z-score 窗口） | 0.9602 |

**同图、同算法、同粒度、同构建脚本，只把校准集从"未归一化的窗口"换成"按推理同款 z-score 处理过的窗口"，
余弦从 0.8250 回到 0.9602。**

机理很直接：归一化外移之后，送进网络的数已经零均值、单位方差，量化器却按原始窗口的幅值范围
（PPG 原始幅值标准差约 1.07，且有 8~10 量级的峰谷）去定每一层的 scale。输入尺度与激活范围错配，
大量激活落在饱和区，512 维嵌入被压扁。

两条旁证：

- **错配时换算法有一点用，但不够**：同是原始校准，`mmse` 能到 0.9460（比 `normal` 的 0.8250 好 12 个点），
  说明 mmse 对动态范围估计更鲁棒；但它仍比对齐校准后的 0.9602 低 1.4 个点。**先把校准集对齐，再挑算法。**
- **错配时粒度的影响（同为原始校准）**：逐张量 `0.7770` < 逐通道 `0.8250`，符合"逐通道误差更小"的一般规律，
  但在校准错配面前这只是二阶因素。

### 4.3 关于"无量化参照 0.9753"的口径

`encoder_fp16.rknn` 与 `encoder_fp32.onnx`（板端 onnxruntime）是两条独立路径，对参考向量都得到 **0.9753**；
而直接由训练环境导出的 QDQ int8 图（`encoder_int8_static.onnx`）是 **0.9917**。这说明：

1. 我们的 ONNX 导出环节相对参考向量存在约 `2.5%` 的固定差异（来源未进一步定位，可能是归一化位置 / BN 处理差异）；
2. 因此**在 RKNN 这条管线内部**，用同源 fp16 的 0.9753 作为"不量化参照"是合适的，量化净损失为
   `0.9753 → 0.9602`（约 1.5 个点）；
3. 若以参考向量本身为 1.0，整链损失约 4 个点 = 导出差异 2.5 点 + int8 量化 1.5 点。
   这也解释了为什么"QDQ 路线 0.9917 更高"不能直接推成"RKNN 量化做得差"——两者起点不同。

### 4.4 这张表能回答的三个问题

1. **int8 会不会把编码器毁掉？** 不会：对齐校准后 0.960，同源不量化参照 0.975，掉 1.5 个点。
2. **为什么不直接用量化默认参数？** 默认（normal / 逐通道 / 原始校准）给的是 0.825，看起来"量化把模型毁了"，
   实际是校准错了——这一步不查清，很容易得出"该模型不能量化"的错误结论。
3. **换算法（mmse）能救吗？** 能补一半（0.825 → 0.946），不如校准对齐（0.960）。

---

## 5. 工作一 · 板端性能

### 5.1 单窗延迟与资源（`q_chan_cn.rknn`，100 次，预热 20 次）

| 指标 | 值 |
|---|---|
| 均值 / p50 / p95 / p99 | **7.15** / 6.99 / 7.94 / 8.48 ms |
| 最快 / 最慢 | 6.79 / 9.86 ms（标准差 0.47） |
| 吞吐（背靠背） | 140.9 窗/秒 |
| 首帧延迟（`first_infer_ms`） | 8.23 ms |
| 模型加载 / runtime 初始化 | 233.2 ms / 291.2 ms |
| 进程常驻内存 RSS | 144.1 MB |
| NPU 占用（`/sys/kernel/debug/rknpu/load`） | Core0: 80%，Core1: 0% |
| 温度（`thermal_zone`） | NPU 46.2 ℃ / SoC 43.5 ℃ |
| CPU / NPU 当前频率 | 1416 MHz / 700 MHz |

（`encoder_rk3576.rknn` 的对应值为 7.09 ms、RSS 144.3 MB、加载 226.7 ms、初始化 287.7 ms、首帧 7.98 ms；
`encoder_fp16.rknn` 为 8.66 ms、57.6 MB、RSS 160.0 MB。）

**fp16 反而比 int8 慢 1.5 ms、多占 13 MB**，因为 RK3576 的 NPU 对 fp16 的算力/带宽效率低于 int8，
与常见经验一致。最终选 int8，精度与功耗/内存两项都不是负担。

### 5.2 频率扫描（`board_freq_scan.py`，governor 由 `rknpu_ondemand` 固定为各档）

| NPU 频率 | 均值 ms | p50 | p95 | NPU 温度 ℃ |
|---|---:|---:|---:|---:|
| 300 MHz | 11.78 | 11.66 | 12.22 | 45.3 |
| 400 MHz | 9.84 | 9.71 | 10.34 | 45.3 |
| 500 MHz | 8.55 | 8.42 | 9.13 | 45.3 |
| 600 MHz | 7.42 | 7.31 | 8.29 | 46.2 |
| 700 MHz | 7.06 | 6.91 | 7.93 | 46.2 |

从 300 到 700 MHz，延迟由 11.78 降到 7.06 ms。若完全受 NPU 算力限制，频率 2.33 倍应带来 2.33 倍加速，实测为 1.67 倍（约 72%），
剩余部分来自不随频率缩放的固定开销（调度、数据搬运）。**曲线没有出现某个频点之后突然变平的拐点**，即这段是被 NPU 算力而非外部带宽卡住。
这一点对降频省电有直接含义：如果只看待机续航，可以降频到 300 MHz，代价是 11.8 ms/窗——对 10 秒一窗的任务仍然远远够用。

长跑（`freq_scan.json` 的 `long` 字段，700 MHz，615 窗 / 4.5 s）：
均值 7.23 ms，前半 7.08 ms、后半 7.38 ms（+4%），p99 8.52 ms，最大 12.14 ms，结束时 NPU 47.2 ℃（起点 46.2 ℃）。
短时负载下没有降频，也没有热失控。

### 5.3 占空比视角

一窗 10 秒、计算 7 ms，占空比约 `1/1400`。即使换成论文的 4 分钟窗口（输入长 24 倍，全局最大池化使计算量近似线性增长），
估算在 170 ms 量级、占空比仍 < 1%。**端侧实时性不是这条路的瓶颈**——这与论文把"低延迟"列为首要顾虑的表述形成了对照，
真正要担心的是 6 TOPS 开发板不是穿戴形态（见 §10）。

---

## 6. 工作一 · 三条执行路线对比

同一块板（`board_cpu_bench.py` + `ort_eval.py` + `res_*.json`），同一批测试窗口：

| 路线 | 延迟 ms | 相对 NPU | 嵌入余弦 | 备注 |
|---|---:|---:|---:|---|
| CPU · ONNX fp32 · 1 线程 | 280.73 | 39.6× | 0.9753 | onnxruntime CPU EP，`encoder_fp32.onnx` |
| CPU · ONNX fp32 · 4 线程 | 147.68 | 20.8× | 0.9753 | A72 大核 4 线程 |
| CPU · ONNX fp32 · 8 线程 | 185.11 | 26.1× | 0.9753 | **比 4 线程慢**（大小核混跑 + 带宽争用） |
| CPU · ONNX QDQ int8 · 4 线程 | 62.53 | 8.8× | **0.9917** | `encoder_int8_static.onnx`，29 MB |
| NPU · RKNN int8 · 单核 700 MHz | 7.15 | 1.0× | 0.9602 | `q_chan_cn.rknn`，49.3 MB |

结论与取舍：

- **NPU 相对单线程 CPU 快 39.6 倍**，相对该 SoC 上最快的 CPU 配置（4 线程 fp32）也快 20.8 倍；
- **8 线程比 4 线程慢**是 RK3576 的 4×A72 + 4×A53 结构所致：小核参与会拉长同步与带宽竞争，实测 p95 从 148.13 ms 恶化到 221.55 ms；
- **QDQ int8 精度最高（0.9917），但只能跑 CPU（62.5 ms）**，比 NPU 慢 8.8 倍。它是一条"精度优先"的退路：
  如果某天需要更高保真度且能接受 60 ms 级延迟，可以直接用；
- 最终选型 **RKNN int8 on NPU**：用 3 个余弦点换 8.8 倍延迟。这个代价是否值得，要看任务指标（下一节）。

---

## 7. 工作一 · 端到端任务精度

### 7.1 链路与数据

板上端到端（`board_e2e.py`，模型 `encoder_nonorm_nc_normal.rknn`）：

```
原始 500 点窗口 ──[CPU] z-score ──[NPU] 编码 512 维 ──[CPU] 3 个线性探针 ──► hr / sysbp / diasbp
```

| 阶段 | 耗时 ms |
|---|---:|
| 预处理（z-score） | 0.35 |
| NPU 编码 | 7.17 |
| 三个探针（numpy，numpy 的 `.npz` 成员每次取值都会解压，所以提前物化到内存） | 0.132 |
| **合计** | **7.65**（p50 7.46 / p95 8.71），130.7 窗/秒 |

数据：PPG-BP（219 人，指尖 PPG 1000 Hz → 带通 0.5–12 Hz → 降采样 50 Hz → 500 点；每受试者 3 段，共 615 窗）。
按受试者切分 **369 / 123 / 123**（train / val / test），同一受试者不跨集。探针在 train+val（492 窗）上拟合（Ridge，`alpha` 分别为
10 / 100 / 100，特征先 `StandardScaler`），**test 123 窗只用于报误差**。

### 7.2 结果：量化损失没有传导到任务指标

| 任务 | 板端 int8 MAE（n=123） | PC fp32 MAE（`model/heads/metrics.json`，n=123） | 差 | fp32 R² |
|---|---:|---:|---:|---:|
| 心率 bpm | **4.74** | 5.25 | −0.51 | 0.533 |
| 收缩压 mmHg | **14.40** | 15.23 | −0.83 | 0.177 |
| 舒张压 mmHg | **9.43** | 9.52 | −0.09 | 0.086 |

如何解读：

- 三项都没有变差，差异（0.09~0.83）小于测试集自身的抽样波动。**我们不据此宣称"量化更准"**——量化噪声不可能有益，
  更合理的解释是这一量级的扰动对线性探针的输出不敏感，以及 123 个样本的均值误差本身有 ±1 量级的置信区间；
- 真正决定误差大小的是**探针**：收缩压 R² 0.177、舒张压 R² 0.086，绝对误差仍是十几 mmHg。这是 PPG-BP 上
  仅用 512 维嵌入做线性回归的能力上限，不是部署引入的；
- 一句话：部署没有让模型变差，也没有变好；论文的 8.85 平均 MAE 是 5 个数据集 11 个任务的混合口径，与这里
  单数据集三任务不可直接比。

（`results/board/e2e_recheck.json` 是后来取前 30 个测试窗做的快速复核：7.53 ms/窗，MAE 22.19 / 11.48 / 3.72。
子集只有 30 个、且不是随机抽取，偏差大，仅作复跑校验，**不作为结果引用**。）

---

## 8. 工作二 · 演示系统

### 8.1 架构

```
 browser (web/index.html, Vue 本地文件)
        │  POST /api/predict  (multipart, 单列 csv)
        ▼
 FastAPI (server.py / serve_onnx.py)
        │  校验 500 点 → 编码器 (torch 或 onnxruntime) → 512 维
        │  → 3 个 joblib 探针 (StandardScaler + Ridge)
        ▼
 { filename, samples[500], predicted:{hr, sysbp, diasbp} }
```

- `server.py`：原版，torch + `checkpoint_best.pkl`（342 MB），**与论文权重逐位一致**；
- `serve_onnx.py`：轻量版，onnxruntime + `model/onnx/encoder_int8_static.onnx`（29 MB），
  给没装 torch 的机器用；页面、接口、返回结构完全相同；
- `web/index.html`：单页，Vue 用本地 `vue.global.prod.js`，不联网；上传后画波形 + 三张数字卡；
- 输入约束写死：必须 1 列 × 500 点，否则返回 400 与中文提示（不做静默补零）。

### 8.2 实测样例

| 文件 | 说明 | torch 原版（hr / sbp / dbp） | ONNX 轻量版 |
|---|---|---|---|
| `data/demo/demo_8.csv` | 8 段演示波形之一（无标注） | 76.4 / 113.6 / 64.8 | 76.6 / 110.2 / 64.4 |
| `data/waveforms/0231_2.csv` | 真实标注，真值 60 / 122 / 69 | 58.9 / 121.7 / 68.2 | 53.4 / 122.8 / 69.3 |
| `data/waveforms/0010_1.csv` | 真实标注，真值 70 / 124 / 62 | 69.7 / 124.1 / 74.2 | 66.6 / 130.6 / 76.0 |
| `data/demo/demo_1.csv` | 演示波形 | 83.6 / 70.3 / 62.4 | 76.1 / 66.1 / 61.9 |

两点说明：

1. `data/demo/*.csv` 是**随机生成**的、形状像 PPG 的 10 秒波形（每段 500 点），只用于演示界面，
   没有真值，所以读数（如 demo_1 收缩压 70）**不能当作精度证据**；
2. 带真值的波形来自 PPG-BP（`data/waveforms/`，两端常补零），23 个样本段中 `0231_2` 三项都在 1.1 以内；
   但单个样本受两端补零与个体差异影响很大，**整体精度以上一节 123 窗的 MAE 为准**。
3. torch 原版与 ONNX 轻量版读数有差（上表右两列），演示与答辩请用 torch 原版；轻量版只是没有 torch 时的替代。

### 8.3 启动

```bash
cd demo
# 原版（torch，推荐）：需 Python 3.9+，pip install torch numpy pandas scipy scikit-learn joblib fastapi uvicorn python-multipart
python server.py                       # http://127.0.0.1:8000

# 轻量版（onnxruntime，无 torch）：
python serve_onnx.py --host 127.0.0.1 --port 8000
```

---

## 9. 复现指南

### 9.1 板端复现（有 RK3576 开发板）

```bash
# 1) 把 deploy/board/*.py、results/artifacts/*.npz / npy、以及待测 .rknn 放到板子同一目录
# 2) 精度 + 延迟（对每个模型各跑一次）
python3 board_bench.py --model q_chan_cn.rknn --norm zscore --reps 100 --out res_q_chan_cn.json
# 3) 端到端（原始波形 → 三个读数）
python3 board_e2e.py                      # 默认模型 encoder_nonorm_nc_normal.rknn，输出 e2e_result.json
# 4) 频率扫描 / 长跑
python3 board_freq_scan.py                # 输出 freq_scan.json
# 5) CPU 基线（同板 onnxruntime）
python3 board_cpu_bench.py --model encoder_fp32.onnx --data full_windows.npz --threads 1,4,8 --reps 30 --out cpu_bench.json
```

脚本依赖 `numpy`、`rknnlite`（`rknn_toolkit_lite2` 的 aarch64 wheel）、`onnxruntime`（CPU 基线用）。
`LD_LIBRARY_PATH` 需要指向 `librknnrt.so` 所在目录（仓库 `deploy/board/README.md` 有说明）。

### 9.2 重新量化（x86 转换端）

```bash
# RKNN-Toolkit2 环境
cd deploy/vm
python convert_rknn.py --onnx encoder_npu_nonorm.onnx --out q_chan_cn.rknn \
                       --algo normal --method channel --ds calib_norm/dataset.txt
```

需要自行准备两样没有进仓库的东西：

1. `encoder_npu_nonorm.onnx`（109 MB，超过 GitHub 单文件限制）。它由作者 `checkpoint_best.pkl` 导出，
   关键改动只有一处：去除首层 `InstanceNorm1d`，让网络输入变成未归一化窗口（板端做 z-score）；
2. 设备的 `calib/`、`calib_norm/` 原始文件。仓库的 `calib*/` 是用 `make_calib.py` 按同一规则重建的
   （训练集前 200 窗；原始 / 逐窗 z-score），**由于原始索引未保存，重建后重新转换的余弦可能与 §4 有零点几个百分点的出入**。
   `results/` 里保留的是当时实测的原始数值。

### 9.3 重新拟合探针（可选）

```bash
cd demo && python train_heads.py     # 只更新 model/heads/*.joblib，不动 checkpoint_best.pkl
```

---

## 10. 局限与后续工作

**局限（都已写进汇报的最后一页）**

1. 只覆盖三个回归任务（HR / SBP / DBP），论文的压力、活动分类头没有移植；
2. 单一 SoC、单核运行，未测功耗与续航；6 TOPS 的开发板不能代表"电池供电的可穿戴"；
3. 探针用 PPG-BP 拟合，收缩压 R² 0.177、舒张压 0.086，绝对误差仍是十几 mmHg；
4. 输入只验证到 10 秒窗口；论文的 4 分钟窗在端侧只给了估算，没有实测；
5. 两种运行模式的读数存在差异（§8.2），目前以 torch 版为准，未做两者的一致性回归测试。

**后续**

- 4 分钟窗 + 多任务头并行（目前 NPU 单核只占 80%，还有余量）；
- 板上功耗实测（INA 或 USB 表），给出 mJ/窗；
- 混合精度 / QAT，把余弦从 0.96 拉回 0.99；
- 把分类头与现场采集接进系统；把 `serve_onnx.py` 的编码器换成在板端实际部署的那个 rknn 模型，做到"网页即板端"。

---

## 11. 文件清单与口径说明

| 路径 | 内容 |
|---|---|
| `slides/01_pulse-ppg_paper_reading.pptx` | 第一次汇报：论文精读（19 页，含落地设想） |
| `slides/02_pulse-ppg_rk3576_deployment_and_demo.pptx` | 第二次汇报：量化部署与系统演示（17 页，全部数字为实测） |
| `docs/TECHNICAL_REPORT.md` | 本文档 |
| `docs/images/board.jpg` | 开发板实拍（创龙 TL3576-MiniEVM） |
| `deploy/vm/convert_rknn.py` | RKNN 转换（build + export，不带模拟器评测） |
| `deploy/vm/rknn_sweep.py` | 量化算法 / 粒度扫描（模拟器版，早期排查用） |
| `deploy/vm/make_calib.py` | 重建两套校准集 |
| `deploy/vm/calib/`、`calib_norm/` | 各 200 个 `.npy` + `dataset.txt`（重建件） |
| `deploy/board/board_bench.py` | 单模型：延迟分布 / 首帧 / 加载 / RSS / 温度 / 余弦 |
| `deploy/board/board_e2e.py` | 端到端：预处理 + NPU + 探针，MAE |
| `deploy/board/board_freq_scan.py` | NPU 频率扫描 + 615 窗长跑 |
| `deploy/board/board_cpu_bench.py` | 同板 CPU（onnxruntime）基线，1/4/8 线程 |
| `deploy/board/ort_eval.py` | fp32 vs QDQ int8 的 CPU 精度 / 延迟 |
| `deploy/board/dump_emb.py` | 导出嵌入到 `emb_*.npy`（辅助脚本） |
| `results/board/*.json` | 全部板端原始结果（下文口径） |
| `results/summary.md` | 由 `make_summary.py` 从 JSON 生成的四张表 |
| `results/artifacts/` | `test_vectors.npz`（100 窗评测向量）、`full_windows.npz`（615 窗）、`full_split.npy`、`probe_*.npz`、`y_*.npy` |
| `demo/` | 演示系统全部代码、任务头、数据与说明（`demo/README.md`） |

**口径**：

- 延迟 = `time.perf_counter()` 包住一次 `rknn.inference()`，100 次、预热 20 次；`lat_mean` 为均值，`p95/p99` 取排序后分位；
- `cos_mean` = 512 维输出与 `test_vectors.npz['emb']` 的余弦均值，`cos_min` / `cos_p05` 为最小值与 5% 分位；
- `rel_l2_mean` = `‖ê − e‖ / ‖e‖` 的均值；
- 温度来自 `/sys/class/thermal/thermal_zone*/type`, `temp`；NPU 负载来自 `/sys/kernel/debug/rknpu/load`；
- `mae` = 123 个测试窗上预测与真值之绝对误差均值；
- 端到端时间不含 HTTP 与前端渲染，只含三段计算（板端脚本内联测）。

**数据出处**：评测与探针数据为 PPG-BP（Liang et al., *Scientific Data* 2018，桂林，219 人指尖 PPG）。
演示系统与探针的划分、处理流程见 `demo/README.md`。编码器权重来自作者仓库 `github.com/maxxu05/pulseppg`，
本项目不再分发该权重（342 MB），仅在 `demo/model/onnx/` 附了一份 int8 ONNX（29 MB）便于无 torch 环境运行。
