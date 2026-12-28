# -*- coding: utf-8 -*-
"""从 PPG-BP 训练切分重建 RKNN 量化校准集（calib / calib_norm 两套）。

    python make_calib.py --windows ../../results/artifacts/full_windows.npz \
                         --split   ../../results/artifacts/full_split.npy \
                         --n 200

产物：
    calib/calib_0000.npy ... calib/dataset.txt        # 原始窗口（未归一化）
    calib_norm/calib_0000.npy ... dataset.txt         # 逐窗 z-score（与板端推理时的输入一致）

说明：设备上当时使用的 200 个窗口索引没有随产物保存，这里按训练集顺序取前 n 个重建；
重新转换得到的模型与 results/ 里的数值可能有小幅差异，以实测为准。
"""
import argparse
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--windows', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--n', type=int, default=200)
    args = ap.parse_args()

    x = np.load(args.windows)['x'].astype(np.float32)          # (N, 1, 500)
    split = np.load(args.split, allow_pickle=True)
    train = np.where(split == 'train')[0][:args.n]
    print(f'[data] total={len(x)} train={int((split == "train").sum())} picked={len(train)}')

    for name, normalise in (('calib', False), ('calib_norm', True)):
        out_dir = os.path.join(HERE, name)
        os.makedirs(out_dir, exist_ok=True)
        lines = []
        for i, idx in enumerate(train):
            w = x[idx].reshape(-1).astype(np.float64)
            if normalise:
                w = (w - w.mean()) / np.sqrt(w.var() + 1e-5)
            p = os.path.join(out_dir, f'calib_{i:04d}.npy')
            np.save(p, w.astype(np.float32).reshape(1, 1, 500))
            lines.append(f'{name}/calib_{i:04d}.npy')
        with open(os.path.join(out_dir, 'dataset.txt'), 'w') as f:
            f.write('\n'.join(lines) + '\n')
        print(f'[ok] {name}: {len(lines)} files')


if __name__ == '__main__':
    main()
