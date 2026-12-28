#!/usr/bin/env python3
"""NPU DVFS sweep + long-run stability on RK3576.

The sweep answers "is the 7 ms a compute bound or a memory/scheduling bound?":
if halving the NPU clock barely moves latency, the NPU is starved by weight
bandwidth or per-node dispatch, not by MAC throughput.

Usage: python3 board_freq_scan.py [--reps 100] [--long 2000]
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

BASE = '/userdata/pulseppg_npu'
DEV = '/sys/class/devfreq/27700000.npu'
FREQS = [300000000, 400000000, 500000000, 600000000, 700000000]


def wr(path, val):
    try:
        with open(path, 'w') as f:
            f.write(str(val))
        return True
    except Exception as e:
        print('  [warn]', path, e)
        return False


def rd(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except Exception:
        return None


def pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, min(len(xs) - 1, int(round(q / 100.0 * (len(xs) - 1)))))]


def temp(name):
    for z in os.listdir('/sys/class/thermal'):
        if not z.startswith('thermal_zone'):
            continue
        if rd(f'/sys/class/thermal/{z}/type') == name:
            v = rd(f'/sys/class/thermal/{z}/temp')
            return round(int(v) / 1000.0, 1) if v else None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=f'{BASE}/encoder_nonorm_nc_normal.rknn')
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--long', type=int, default=0, help='extra long-run reps at 700MHz')
    ap.add_argument('--out', default=f'{BASE}/freq_scan.json')
    args = ap.parse_args()

    d = np.load(f'{BASE}/full_windows.npz')
    X = d['xnorm'].astype(np.float32)

    rk = RKNNLite()
    assert rk.load_rknn(args.model) == 0
    assert rk.init_runtime() == 0

    def infer(i):
        x = np.ascontiguousarray(X[i], dtype=np.float32).reshape(1, 1, 1, 500)
        return rk.inference(inputs=[x], data_format='nchw')

    for i in range(20):
        infer(i)

    res = {'freqs': [], 'governor_before': rd(f'{DEV}/governor')}
    wr(f'{DEV}/governor', 'userspace')
    time.sleep(0.3)
    for f in FREQS:
        wr(f'{DEV}/userspace/set_freq', f)
        time.sleep(0.4)
        cur = rd(f'{DEV}/cur_freq')
        lat = []
        n = min(args.reps, len(X))
        for i in range(n):
            s = time.perf_counter()
            infer(i)
            lat.append((time.perf_counter() - s) * 1000)
        rec = {'set_hz': f, 'cur_hz': cur,
               'mean': round(statistics.fmean(lat), 2),
               'p50': round(pct(lat, 50), 2),
               'p95': round(pct(lat, 95), 2),
               'npu_temp': temp('npu-thermal')}
        res['freqs'].append(rec)
        print('[freq]', json.dumps(rec), flush=True)
    wr(f'{DEV}/governor', 'rknpu_ondemand')

    if args.long:
        print(f'[long] {args.long} inferences at default governor ...', flush=True)
        lat, temps = [], []
        n = min(args.long, len(X))
        t0 = time.perf_counter()
        for i in range(n):
            s = time.perf_counter()
            infer(i % len(X))
            lat.append((time.perf_counter() - s) * 1000)
            if i % 200 == 0:
                temps.append([i, temp('npu-thermal'), round(lat[-1], 2)])
        el = time.perf_counter() - t0
        half = len(lat) // 2
        res['long'] = {
            'n': n, 'elapsed_s': round(el, 1),
            'mean_all': round(statistics.fmean(lat), 2),
            'mean_first_half': round(statistics.fmean(lat[:half]), 2),
            'mean_second_half': round(statistics.fmean(lat[half:]), 2),
            'p50': round(pct(lat, 50), 2), 'p99': round(pct(lat, 99), 2),
            'max': round(max(lat), 2),
            'temp_trace': temps,
            'npu_temp_end': temp('npu-thermal'),
        }
        print('[long]', json.dumps(res['long']), flush=True)

    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print('written', args.out)
    rk.release()


if __name__ == '__main__':
    main()
