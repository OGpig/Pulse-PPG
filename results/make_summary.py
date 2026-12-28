# -*- coding: utf-8 -*-
"""从 results/board/*.json 生成 results/summary.md 里的四张表。

    python make_summary.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BOARD = os.path.join(HERE, 'board')

# (json 文件, 显示名, 量化方式, 校准集, 板端输入处理)
CONFIGS = [
    ('res_encoder_fp16_z.json', 'encoder_fp16.rknn', 'fp16（不量化）', '—', '先 z-score'),
    ('res_encoder_rk3576.json', 'encoder_rk3576.rknn', 'int8 normal 逐通道', '原始窗口', '图内归一化，不做 z-score'),
    ('res_encoder_nonorm_normal.json', 'encoder_nonorm_normal.rknn', 'int8 normal 逐通道', '原始窗口', '先 z-score'),
    ('res_q_tensor.json', 'q_tensor_normal.rknn', 'int8 normal 逐张量', '原始窗口', '先 z-score'),
    ('res_encoder_nonorm_mmse.json', 'encoder_nonorm_mmse.rknn', 'int8 mmse 逐通道', '原始窗口', '先 z-score'),
    ('res_q_chan_cn.json', 'q_chan_cn.rknn ★', 'int8 normal 逐通道', '归一化窗口', '先 z-score'),
]


def load(name):
    with open(os.path.join(BOARD, name), encoding='utf-8') as f:
        return json.load(f)


def table_quant():
    lines = [
        '| 模型文件 | 量化方式 | 校准集 | 板端输入 | 大小 MB | 均值 ms | p50 | p95 | p99 | 吞吐 FPS | cos 均值 | cos P5 | cos 最低 | 相对 L2 |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for fn, name, q, cal, inp in CONFIGS:
        r = load(fn)['result']
        lines.append(
            f"| `{name}` | {q} | {cal} | {inp} | {r['model_MB']:.2f} | {r['lat_mean']:.2f} | "
            f"{r['lat_p50']:.2f} | {r['lat_p95']:.2f} | {r['lat_p99']:.2f} | {r['fps']:.1f} | "
            f"{r['cos_mean']:.4f} | {r['cos_p05']:.4f} | {r['cos_min']:.4f} | {r['rel_l2_mean']:.4f} |"
        )
    lines.append('')
    lines.append('> ★ 为最终用于端到端与演示系统的模型。另有两份同配置的独立重建：`encoder_nonorm_normal.rknn`（0.824982）与')
    lines.append('> `encoder_nonorm_nc_normal.rknn`（0.960173），与上表对应行完全一致，说明该结果可复现。')
    return '\n'.join(lines)


def table_e2e():
    r = load('e2e_result.json')
    lines = [
        '| 阶段 | 耗时 ms | 说明 |',
        '|---|---:|---|',
        f"| 预处理（z-score） | {r['preprocess_ms']:.2f} | CPU，逐窗均值/方差 |",
        f"| 编码（RKNN int8） | {r['npu_ms']:.2f} | NPU，`encoder_nonorm_nc_normal.rknn` |",
        f"| 三个线性探针 | {r['probe_ms']:.3f} | CPU，numpy 手写点积 |",
        f"| **合计** | **{r['total_mean_ms']:.2f}** | p50 {r['total_p50_ms']:.2f} / p95 {r['total_p95_ms']:.2f} ms，{r['throughput_fps']:.1f} 窗/秒，n={r['n']} |",
        '',
        '| 任务 | 板端 int8 MAE | PC fp32 MAE（`demo/model/heads/metrics.json`） | 差值 | R²（fp32） |',
        '|---|---:|---:|---:|---:|',
        f"| 心率（bpm） | {r['mae']['hr']:.2f} | 5.25 | {r['mae']['hr'] - 5.25:+.2f} | 0.533 |",
        f"| 收缩压（mmHg） | {r['mae']['sysbp']:.2f} | 15.23 | {r['mae']['sysbp'] - 15.23:+.2f} | 0.177 |",
        f"| 舒张压（mmHg） | {r['mae']['diasbp']:.2f} | 9.52 | {r['mae']['diasbp'] - 9.52:+.2f} | 0.086 |",
    ]
    return '\n'.join(lines)


def table_routes():
    cpu = {r['threads']: r for r in load('cpu_bench.json')}
    ort = load('ort_eval.json')
    npu = load('res_q_chan_cn.json')['result']
    ref = load('res_encoder_rk3576.json')['result']['lat_mean']   # 7.09 ms，全表最快的单核配置
    rows = [
        ('板内 CPU · ONNX fp32 · 单线程', cpu[1]['mean'], 0.9753, '`encoder_fp32.onnx`，同板 onnxruntime'),
        ('板内 CPU · ONNX fp32 · 4 线程', cpu[4]['mean'], 0.9753, '同上'),
        ('板内 CPU · ONNX fp32 · 8 线程', cpu[8]['mean'], 0.9753, '大小核争用，反而慢于 4 线程'),
        ('板内 CPU · ONNX QDQ int8 · 4 线程', ort['int8_qdq_ort']['mean_ms'], ort['int8_qdq_ort']['cos_mean'], '`encoder_int8_static.onnx`，29 MB'),
        ('NPU · RKNN int8 · 单核 700 MHz', npu['lat_mean'], npu['cos_mean'], '`q_chan_cn.rknn`，49.3 MB'),
    ]
    lines = ['| 路线 | 延迟 ms | 相对 NPU 倍数 | 嵌入余弦 | 备注 |', '|---|---:|---:|---:|---|']
    for name, ms, cos, note in rows:
        lines.append(f'| {name} | {ms:.2f} | {ms / ref:.1f}× | {cos:.4f} | {note} |')
    return '\n'.join(lines)


def table_freq():
    d = load('freq_scan.json')
    lines = ['| NPU 频率 | 均值 ms | p50 | p95 | NPU 温度 ℃ |', '|---|---:|---:|---:|---:|']
    for r in d['freqs']:
        lines.append(f"| {r['set_hz'] // 1000000} MHz | {r['mean']:.2f} | {r['p50']:.2f} | {r['p95']:.2f} | {r['npu_temp']:.1f} |")
    lo = d['long']
    lines.append('')
    lines.append(
        f"长跑（700 MHz，{lo['n']} 窗 / {lo['elapsed_s']} s）：均值 {lo['mean_all']:.2f} ms，前半 {lo['mean_first_half']:.2f} ms，"
        f"后半 {lo['mean_second_half']:.2f} ms，p50 {lo['p50']:.2f} ms，p99 {lo['p99']:.2f} ms，最大 {lo['max']:.2f} ms，结束时 NPU {lo['npu_temp_end']:.1f} ℃。"
    )
    return '\n'.join(lines)


def main():
    md = '\n\n'.join([
        '# 结果汇总（由 `make_summary.py` 从 `board/*.json` 自动生成）',
        '## 1. 量化配置对照（板端 100 次推理 + 20 次预热，`test_vectors.npz` 100 个窗口）\n\n' + table_quant(),
        '## 2. 端到端（原始波形 → 心率 / 收缩压 / 舒张压，n=123 测试窗）\n\n' + table_e2e(),
        '## 3. 三条执行路线（同板对比；倍数为相对 7.09 ms 最快 NPU 配置）\n\n' + table_routes(),
        '## 4. 频率扫描与长跑稳定性\n\n' + table_freq(),
    ]) + '\n'
    out = os.path.join(HERE, 'summary.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(md)
    print('wrote', out)


if __name__ == '__main__':
    main()
