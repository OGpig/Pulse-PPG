#!/usr/bin/env python3
"""Pulse-PPG encoder on RK3576 NPU -- latency / accuracy benchmark.

Run on the board:
    LD_LIBRARY_PATH=/userdata/pulseppg_npu/lib python3 board_bench.py

Measures
  * cold start (load_rknn + init_runtime)
  * first-inference latency
  * steady-state per-window latency: mean / p50 / p95 / p99 / min / max
  * throughput under a back-to-back loop
  * embedding cosine vs the fp32 torch reference
  * NPU load, npu/ddr temperature, cpu freq, rss
"""
import argparse
import json
import os
import statistics
import subprocess
import time

import numpy as np

os.environ.setdefault('LD_LIBRARY_PATH', '/userdata/pulseppg_npu/lib')
from rknnlite.api import RKNNLite       # noqa: E402

CORES = {
    'auto': RKNNLite.NPU_CORE_AUTO,
    '0': RKNNLite.NPU_CORE_0,
    '1': RKNNLite.NPU_CORE_1,
    '0_1': RKNNLite.NPU_CORE_0_1,
}


def sh(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except Exception:
        return default


def npu_load():
    return sh('/sys/kernel/debug/rknpu/load', '')


def temps():
    out = {}
    for z in sorted(os.listdir('/sys/class/thermal')):
        if not z.startswith('thermal_zone'):
            continue
        t = sh(f'/sys/class/thermal/{z}/type')
        v = sh(f'/sys/class/thermal/{z}/temp')
        if t and v:
            out[t] = int(v) / 1000.0
    return out


def rss_mb():
    v = sh('/proc/self/status', '')
    for line in v.splitlines():
        if line.startswith('VmRSS:'):
            return round(int(line.split()[1]) / 1024, 1)
    return None


def pct(xs, q):
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(q / 100.0 * (len(xs) - 1)))))
    return xs[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/userdata/pulseppg_npu/encoder_rk3576.rknn')
    ap.add_argument('--vec', default='/userdata/pulseppg_npu/test_vectors.npz')
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--core', default='auto', choices=list(CORES))
    ap.add_argument('--norm', default='none', choices=['none', 'zscore'],
                    help='none: model starts with InstanceNorm; '
                         'zscore: feed pre-normalised windows (nonorm model)')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    d = np.load(args.vec)
    X = d['xnorm' if args.norm == 'zscore' else 'x'].astype(np.float32)
    E = d['emb'].astype(np.float32)
    print(f'[data] {X.shape} -> {E.shape}  model={os.path.basename(args.model)} '
          f'norm={args.norm}')

    t0 = time.perf_counter()
    rk = RKNNLite()
    print('[load_rknn]', rk.load_rknn(args.model))
    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()
    print('[init_runtime core=%s]' % args.core,
          rk.init_runtime(core_mask=CORES[args.core]))
    t_init = time.perf_counter() - t1

    def infer(i):
        return rk.inference(inputs=[X[i][None, None, :]], data_format='nchw')[0]

    # -- first inference (cold) --
    t2 = time.perf_counter()
    o = infer(0)
    t_first = (time.perf_counter() - t2) * 1000
    print(f'[first] {t_first:.1f} ms  out={np.asarray(o).shape}')

    # -- warmup --
    for i in range(args.warmup):
        infer(i % len(X))

    # -- steady state, one inference per timed call --
    lat = []
    n = min(args.reps, len(X))
    for i in range(n):
        s = time.perf_counter()
        infer(i)
        lat.append((time.perf_counter() - s) * 1000)

    # -- back-to-back throughput (no per-call Python timing overhead) --
    m = min(args.reps, len(X))
    s = time.perf_counter()
    for i in range(m):
        infer(i)
    thr = (time.perf_counter() - s) / m * 1000

    # -- accuracy --
    outs = []
    for i in range(len(X)):
        outs.append(np.asarray(infer(i)).reshape(-1))
    Eh = np.stack(outs)
    num = np.sum(Eh * E, 1)
    den = np.linalg.norm(Eh, axis=1) * np.linalg.norm(E, axis=1) + 1e-12
    cos = num / den
    rel = np.linalg.norm(Eh - E, axis=1) / (np.linalg.norm(E, axis=1) + 1e-12)

    res = {
        'model': os.path.basename(args.model),
        'model_MB': round(os.path.getsize(args.model) / 1e6, 2),
        'core': args.core, 'norm': args.norm,
        'load_ms': round(t_load * 1000, 1),
        'init_ms': round(t_init * 1000, 1),
        'first_infer_ms': round(t_first, 2),
        'n': n,
        'lat_mean': round(statistics.fmean(lat), 2),
        'lat_p50': round(pct(lat, 50), 2),
        'lat_p95': round(pct(lat, 95), 2),
        'lat_p99': round(pct(lat, 99), 2),
        'lat_min': round(min(lat), 2),
        'lat_max': round(max(lat), 2),
        'lat_std': round(statistics.pstdev(lat), 2),
        'b2b_ms_per_infer': round(thr, 2),
        'fps': round(1000 / thr, 1),
        'cos_mean': round(float(cos.mean()), 6),
        'cos_min': round(float(cos.min()), 6),
        'cos_p05': round(float(np.percentile(cos, 5)), 6),
        'rel_l2_mean': round(float(rel.mean()), 6),
        'rss_MB': rss_mb(),
        'npu_load': npu_load(),
        'temps_C': temps(),
        'cpu_cur_khz': sh('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq'),
        'npu_cur_hz': sh('/sys/class/devfreq/27700000.npu/cur_freq'),
    }
    print('\n===== RESULT =====')
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'args': vars(args), 'result': res,
                       'lat_all': [round(x, 3) for x in lat]}, f, indent=2)
        print('written', args.out)
    rk.release()


if __name__ == '__main__':
    main()
