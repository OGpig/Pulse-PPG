# -*- coding: utf-8 -*-
"""Sweep RKNN quantization settings and report embedding cosine vs fp32.

The first build (normal / per-channel) gave cos=0.959, well below the 0.9917
that onnxruntime QDQ static quantisation reaches, so the quantiser settings
matter.  This tries several algorithms and keeps the best.

Run in the RKNN-Toolkit2 conda env on the VM.
"""
import json
import os
import sys
import time

import numpy as np
from rknn.api import RKNN

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(HERE, 'encoder_npu.onnx')
DS = os.path.join(HERE, 'calib', 'dataset.txt')
VEC = os.path.join(HERE, 'test_vectors.npz')

d = np.load(VEC)
X, E = d['x'], d['emb']
N_SIM = 30


def try_cfg(algo, method='channel', opt=3, tag=''):
    name = f'{algo}_{method}{tag}'
    out = os.path.join(HERE, f'sweep_{name}.rknn')
    print(f'\n===== {name} =====', flush=True)
    t0 = time.time()
    rk = RKNN(verbose=False)
    rk.config(target_platform='rk3576', optimization_level=opt,
              quantized_algorithm=algo, quantized_method=method,
              compress_weight=False, single_core_mode=False)
    if rk.load_onnx(model=ONNX) != 0:
        return {'tag': name, 'error': 'load'}
    if rk.build(do_quantization=True, dataset=DS) != 0:
        return {'tag': name, 'error': 'build'}
    if rk.export_rknn(out) != 0:
        return {'tag': name, 'error': 'export'}
    size = round(os.path.getsize(out) / 1e6, 2)
    r = {'tag': name, 'size_MB': size, 'build_s': round(time.time() - t0, 1)}
    if rk.init_runtime() == 0:
        outs = []
        for i in range(N_SIM):
            o = rk.inference(inputs=[X[i][None, None, :]], data_format='nchw')[0]
            outs.append(np.asarray(o).reshape(-1))
        Eh = np.stack(outs)
        cos = float(np.mean(np.sum(Eh * E[:N_SIM], 1) /
                            (np.linalg.norm(Eh, axis=1) * np.linalg.norm(E[:N_SIM], axis=1) + 1e-12)))
        cos_min = float(np.min(np.sum(Eh * E[:N_SIM], 1) /
                               (np.linalg.norm(Eh, axis=1) * np.linalg.norm(E[:N_SIM], axis=1) + 1e-12)))
        rel = float(np.mean(np.linalg.norm(Eh - E[:N_SIM], axis=1) /
                            np.linalg.norm(E[:N_SIM], axis=1)))
        r.update({'cos': round(cos, 6), 'cos_min': round(cos_min, 6),
                  'rel_l2': round(rel, 6)})
        print(f'[result] {r}', flush=True)
    rk.release()
    return r


def main():
    results = []
    for algo in ['normal', 'mmse', 'kl_divergence']:
        results.append(try_cfg(algo))
    # per-tensor as a control (usually worse, but cheap to check)
    results.append(try_cfg('normal', method='layer'))
    results.sort(key=lambda r: -r.get('cos', -1))
    print('\n===== ranking =====')
    for r in results:
        print(r)
    with open(os.path.join(HERE, 'sweep.json'), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
