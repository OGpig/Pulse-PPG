#!/usr/bin/env python3
"""CPU baseline on the RK3576 SoC (onnxruntime), for the NPU speed-up ratio.

The board has 4xA72 + 4xA53.  We measure 1 thread (comparable to the
torch.set_num_threads(1) figure used in the report) and all-8-thread runs.

Usage: python3 board_cpu_bench.py --model encoder_fp32.onnx --input x
"""
import argparse
import json
import os
import statistics
import time

import numpy as np
import onnxruntime as ort


def pct(xs, q):
    xs = sorted(xs)
    return xs[max(0, min(len(xs) - 1, int(round(q / 100.0 * (len(xs) - 1)))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default='/userdata/pulseppg_npu/full_windows.npz')
    ap.add_argument('--input', default='x')
    ap.add_argument('--key', default='x', help='array name in the npz')
    ap.add_argument('--layout', default='3d', choices=['3d', '4d'],
                    help='3d: (N,1,500); 4d: (N,1,1,500)')
    ap.add_argument('--threads', default='1,4,8')
    ap.add_argument('--reps', type=int, default=30)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    d = np.load(args.data)
    X = d[args.key].astype(np.float32)
    print(f'[data] {args.model} {X.shape} layout={args.layout}')

    results = []
    for nt in [int(t) for t in args.threads.split(',')]:
        so = ort.SessionOptions()
        so.intra_op_num_threads = nt
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        t0 = time.perf_counter()
        sess = ort.InferenceSession(args.model, so, providers=['CPUExecutionProvider'])
        load_ms = (time.perf_counter() - t0) * 1000
        name = sess.get_inputs()[0].name

        def run(i):
            x = X[i][None, None, :] if args.layout == '4d' else X[i][None, :, :]
            return sess.run(None, {name: x})[0]

        for i in range(3):
            run(i)
        lat = []
        n = min(args.reps, len(X))
        for i in range(n):
            s = time.perf_counter()
            run(i)
            lat.append((time.perf_counter() - s) * 1000)
        rec = {'model': os.path.basename(args.model), 'threads': nt,
               'load_ms': round(load_ms, 1), 'n': n,
               'mean': round(statistics.fmean(lat), 2),
               'p50': round(pct(lat, 50), 2), 'p95': round(pct(lat, 95), 2),
               'min': round(min(lat), 2), 'max': round(max(lat), 2)}
        results.append(rec)
        print('[cpu]', json.dumps(rec), flush=True)

    if args.out:
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)
        print('written', args.out)


if __name__ == '__main__':
    main()
