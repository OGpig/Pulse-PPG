# results/ · 实验数据与结果

```
results/
├── summary.md          四张汇总表（由 make_summary.py 从 board/*.json 生成，勿手改）
├── make_summary.py     生成脚本
├── board/              板端实测原始结果（JSON，未加工）
└── artifacts/          评测与训练用的数组（npz / npy）
```

## board/ 文件对照

| 文件 | 对应模型 / 配置 | 关键内容 |
|---|---|---|
| `res_encoder_fp16_z.json` | `encoder_fp16.rknn`，fp16，z-score 输入 | 不量化参照：8.66 ms，cos 0.9753 |
| `res_encoder_fp16.json` | 同模型但喂原始窗口（`--norm none`） | 错误口径，cos 0.7772，仅保留作对照，**不要引用** |
| `res_encoder_rk3576.json` | `encoder_rk3576.rknn`，int8，图内归一化，原始校准 | 7.09 ms，cos 0.9585（全表最快） |
| `res_encoder_nonorm_normal.json` | `encoder_nonorm_normal.rknn`，int8，逐通道，原始校准 | 7.08 ms，cos 0.824982 |
| `res_q_chan.json` | `q_chan_normal.rknn`（上者独立重建） | 7.16 ms，cos 0.824982（逐位一致） |
| `res_q_tensor.json` | `q_tensor_normal.rknn`，int8 **逐张量**，原始校准 | 7.13 ms，cos 0.7770 |
| `res_encoder_nonorm_mmse.json` | `encoder_nonorm_mmse.rknn`，**mmse**，原始校准 | 7.11 ms，cos 0.9460 |
| `res_nonorm_nc_normal.json` | `encoder_nonorm_nc_normal.rknn`，逐通道，**归一化校准** | 7.12 ms，cos 0.960173 |
| `res_q_chan_cn.json` | `q_chan_cn.rknn`（上者独立重建）★ | 7.15 ms，cos 0.960173（逐位一致） |
| `e2e_result.json` | 端到端，n=123 测试窗 | 7.65 ms/窗；MAE 4.74 / 14.40 / 9.43 |
| `e2e_recheck.json` | 同上，仅前 30 窗复核 | 子集偏差大，不作结果引用 |
| `freq_scan.json` | 300~700 MHz 逐档 + 615 窗长跑 | 11.78 → 7.06 ms；长跑均值 7.23 ms |
| `cpu_bench.json` | 同板 CPU，ONNX fp32，1/4/8 线程 | 280.73 / 147.68 / 185.11 ms |
| `ort_eval.json` | 同板 CPU，fp32 ONNX vs QDQ int8 ONNX | fp32 145.16 ms / cos 0.9753；QDQ 62.53 ms / cos 0.9917 |

字段口径（`res_*.json` 的 `result`）：

- `lat_mean / lat_p50 / lat_p95 / lat_p99 / lat_min / lat_max / lat_std`：每次 `rknn.inference()` 的墙钟耗时（ms），`reps` 次；
- `fps`：背靠背推理吞吐；`b2b_ms_per_infer`：对应单次均值；
- `load_ms / init_ms / first_infer_ms`：模型加载、runtime 初始化、首帧延迟；
- `cos_mean / cos_min / cos_p05 / rel_l2_mean`：与 `test_vectors.npz['emb']` 的余弦均值、最小值、5% 分位、相对 L2；
- `rss_MB`：进程 VmRSS；`npu_load`：`/sys/kernel/debug/rknpu/load` 原文；`temps_C`：各 thermal_zone 的 type→温度；
- `cpu_cur_khz / npu_cur_hz`：测时的 CPU / NPU 频率。

## artifacts/ 文件对照

| 文件 | 内容 |
|---|---|
| `test_vectors.npz` | 100 个 PPG-BP 窗口：`x`(100,1,500) 原始、`xnorm` 逐窗 z-score、`emb`(100,512) fp32 参考向量 |
| `full_windows.npz` | 615 个窗口：`x`、`xnorm`、`emb_fp32`(615,512) |
| `full_split.npy` | 615 个窗口的 `train / val / test` 标记（369 / 123 / 123，按受试者切分） |
| `y_hr.npy`、`y_sysbp.npy`、`y_diasbp.npy` | 615 个窗口的标签 |
| `probe_hr.npz`、`probe_sysbp.npz`、`probe_diasbp.npz` | 线性探针在板端推理用的系数：`coef`、`mean`、`scale`、`intercept`（`StandardScaler` + `Ridge` 展开） |

## 重新生成汇总表

```bash
python make_summary.py      # 读 board/*.json，重写 summary.md
```

`summary.md` 中的每个数字都直接来自 JSON；如果改了 JSON 或增删模型，重跑这个脚本即可。

## 重新生成 artifacts

- `test_vectors.npz` / `full_windows.npz` 需要 `checkpoint_best.pkl` 与 PPG-BP 原始数据，仓库不存生成脚本
  （当时的导出脚本依赖 torch，且输出的是 fp32 嵌入）；
- `probe_*.npz` 与 `demo/model/heads/*.joblib` 是同一组探针的两种存法（前者给板端 numpy 用，后者给 demo 用）。
  `demo/train_heads.py` 可重训 `.joblib`，但板端 `.npz` 未随附生成脚本。
