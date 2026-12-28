# -*- coding: utf-8 -*-
"""Convert an NPU-friendly ONNX to RKNN (rk3576) -- build only, no simulator.

The RKNN PC simulator takes ~30 s/inference on this 610-node graph and tends
to hang, so accuracy is always measured on the real board instead.

Usage:
    python convert_rknn.py --onnx encoder_npu_nonorm.onnx \
                           --out encoder_nonorm.rknn --algo mmse
"""
import argparse
import json
import os
import time

from rknn.api import RKNN

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', default='encoder_npu.onnx')
    ap.add_argument('--out', default='encoder_rk3576.rknn')
    ap.add_argument('--ds', default='calib/dataset.txt')
    ap.add_argument('--algo', default='normal',
                    choices=['normal', 'mmse', 'kl_divergence'])
    ap.add_argument('--method', default='channel', choices=['channel', 'layer'])
    ap.add_argument('--opt', type=int, default=3)
    ap.add_argument('--compress', action='store_true')
    ap.add_argument('--no-quant', action='store_true')
    args = ap.parse_args()

    onnx = args.onnx if os.path.isabs(args.onnx) else os.path.join(HERE, args.onnx)
    out = args.out if os.path.isabs(args.out) else os.path.join(HERE, args.out)
    ds = args.ds if os.path.isabs(args.ds) else os.path.join(HERE, args.ds)

    print(f'[cfg] onnx={os.path.basename(onnx)} out={os.path.basename(out)} '
          f'algo={args.algo} method={args.method} quant={not args.no_quant}', flush=True)
    t0 = time.time()
    rk = RKNN(verbose=False)
    rk.config(target_platform='rk3576', optimization_level=args.opt,
              quantized_algorithm=args.algo, quantized_method=args.method,
              compress_weight=args.compress, single_core_mode=False)
    if rk.load_onnx(model=onnx) != 0:
        raise SystemExit('load_onnx failed')
    t1 = time.time()
    if rk.build(do_quantization=not args.no_quant,
                dataset=None if args.no_quant else ds) != 0:
        raise SystemExit('build failed')
    t2 = time.time()
    if rk.export_rknn(out) != 0:
        raise SystemExit('export failed')
    size = os.path.getsize(out) / 1e6
    print(f'[ok] load={t1-t0:.1f}s build={t2-t1:.1f}s size={size:.2f} MB -> {out}',
          flush=True)
    rk.release()
    meta = {'onnx': os.path.basename(onnx), 'out': os.path.basename(out),
            'algo': args.algo, 'method': args.method, 'size_MB': round(size, 2),
            'build_s': round(t2 - t1, 1)}
    with open(out + '.json', 'w') as f:
        json.dump(meta, f, indent=2)


if __name__ == '__main__':
    main()
