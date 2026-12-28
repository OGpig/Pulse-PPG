#!/usr/bin/env python3
"""End-to-end on the RK3576: raw PPG window -> SBP / DBP / HR.

Chain:  z-score (CPU) -> encoder (NPU) -> 3 linear probes (CPU)

Reports per-stage latency and the MAE over the test split, so the number can
be compared against the Windows-side probe_eval.json.

Usage: python3 board_e2e.py [--reps N]
"""
import argparse
import json
import os
import statistics
import time

import numpy as np

os.environ.setdefault('LD_LIBRARY_PATH', '/userdata/pulseppg_npu/lib')
from rknnlite.api import RKNNLite       # noqa: E402

TASKS = ['sysbp', 'diasbp', 'hr']
BASE = '/userdata/pulseppg_npu'


def pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, min(len(xs) - 1, int(round(q / 100.0 * (len(xs) - 1)))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=f'{BASE}/encoder_nonorm_nc_normal.rknn')
    ap.add_argument('--data', default=f'{BASE}/full_windows.npz')
    ap.add_argument('--split', default=f'{BASE}/full_split.npy')
    ap.add_argument('--reps', type=int, default=0, help='0 = all test windows')
    ap.add_argument('--out', default=f'{BASE}/e2e_result.json')
    args = ap.parse_args()

    d = np.load(args.data)
    X = d['x'].astype(np.float32)              # raw windows, (N,1,500)
    sp = np.load(args.split)
    te = np.where(sp == 'test')[0]
    print(f'[data] all={len(X)} test={len(te)}')

    y = {t: np.load(f'{BASE}/y_{t}.npy').astype(np.float64) for t in TASKS}
    # NpzFile members are decompressed on *every* __getitem__, which costs
    # ~7 ms per window if read inside the loop.  Materialise them once.
    probes = {}
    for t in TASKS:
        z = np.load(f'{BASE}/probe_{t}.npz')
        probes[t] = dict(coef=z['coef'].copy(), mean=z['mean'].copy(),
                         scale=z['scale'].copy(),
                         intercept=np.float32(z['intercept']))
        z.close()

    rk = RKNNLite()
    assert rk.load_rknn(args.model) == 0
    assert rk.init_runtime() == 0

    def infer(xn):
        inp = np.ascontiguousarray(xn, dtype=np.float32).reshape(1, 1, 1, 500)
        return np.asarray(rk.inference(
            inputs=[inp], data_format='nchw')[0]).reshape(-1)

    for i in range(5):
        infer((X[i] - X[i].mean()) / np.sqrt(X[i].var() + 1e-5))

    idx = te if args.reps == 0 else te[:args.reps]
    t_pre, t_npu, t_probe, t_tot = [], [], [], []
    preds = {t: [] for t in TASKS}
    for i in idx:
        x = X[i].reshape(-1)
        s0 = time.perf_counter()
        xn = (x - x.mean()) / np.sqrt(x.var() + 1e-5)
        s1 = time.perf_counter()
        e = infer(xn)
        s2 = time.perf_counter()
        for t in TASKS:
            p = probes[t]
            z = (e - p['mean']) / p['scale']
            preds[t].append(float(z @ p['coef'] + p['intercept']))
        s3 = time.perf_counter()
        t_pre.append((s1 - s0) * 1000)
        t_npu.append((s2 - s1) * 1000)
        t_probe.append((s3 - s2) * 1000)
        t_tot.append((s3 - s0) * 1000)

    res = {'model': os.path.basename(args.model), 'n': len(idx),
           'preprocess_ms': round(statistics.fmean(t_pre), 3),
           'npu_ms': round(statistics.fmean(t_npu), 3),
           'probe_ms': round(statistics.fmean(t_probe), 3),
           'total_mean_ms': round(statistics.fmean(t_tot), 3),
           'total_p50_ms': round(pct(t_tot, 50), 3),
           'total_p95_ms': round(pct(t_tot, 95), 3),
           'throughput_fps': round(1000 / statistics.fmean(t_tot), 1),
           'mae': {}}
    for t in TASKS:
        r = float(np.abs(np.array(preds[t]) - y[t][idx]).mean())
        res['mae'][t] = round(r, 4)
    print('\n===== E2E =====')
    print(json.dumps(res, indent=2))
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print('written', args.out)
    rk.release()


if __name__ == '__main__':
    main()
