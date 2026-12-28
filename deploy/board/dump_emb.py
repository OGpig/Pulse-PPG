#!/usr/bin/env python3
"""Dump embeddings for every window with a given .rknn model.

Usage:
    python3 dump_emb.py --model encoder_fp16.rknn --norm zscore --out emb_fp16.npy
"""
import argparse
import os
import time

import numpy as np

os.environ.setdefault('LD_LIBRARY_PATH', '/userdata/pulseppg_npu/lib')
from rknnlite.api import RKNNLite       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', default='/userdata/pulseppg_npu/full_windows.npz')
    ap.add_argument('--norm', default='zscore', choices=['none', 'zscore'])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    d = np.load(args.data)
    X = d['xnorm' if args.norm == 'zscore' else 'x'].astype(np.float32)
    print(f'[data] {X.shape}')

    rk = RKNNLite()
    assert rk.load_rknn(args.model) == 0
    assert rk.init_runtime() == 0
    # warmup
    for i in range(5):
        rk.inference(inputs=[X[i][None, None, :]], data_format='nchw')

    t0 = time.perf_counter()
    E = np.empty((len(X), 512), dtype=np.float32)
    for i in range(len(X)):
        E[i] = np.asarray(rk.inference(
            inputs=[X[i][None, None, :]], data_format='nchw')[0]).reshape(-1)
    dt = (time.perf_counter() - t0) / len(X) * 1000
    np.save(args.out, E)
    print(f'[done] {args.out}  shape={E.shape}  {dt:.2f} ms/window '
          f'mean={E.mean():.3f} std={E.std():.3f}')
    rk.release()


if __name__ == '__main__':
    main()
