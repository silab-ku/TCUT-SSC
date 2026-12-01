"""Sleep-EDF: npz files written by tinysleepnet/prepare_sleepedf.py -> h5 files read by this repository.

Each <name>.npz (x: (N, 3000) float32 Fpz-Cz epochs at 100 Hz, y: (N,) labels 0-4) becomes
<out_dir>/<name[:6]>.h5, e.g. SC4001E0.npz -> SC4001.h5 (splits/edfx*.json use these names), with
    data/raw    (N, 3000)     float64   x
    data/label  (N,)          int32     y
    data/stft   (N, 129, 29)  float64   log(|STFT(x)| + 1e-7); Hamming window of 200 samples (2 s),
                                        100-sample overlap, 256-point FFT, no padding.

Usage:
    python make_h5.py --npz_dir <prepare_sleepedf.py output_dir> --out_dir <edfx data_dir>
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy import signal


def log_stft(x):
    _, _, spec = signal.stft(x, fs=100, window='hamming', nperseg=200, noverlap=100, nfft=256,
                             padded=False, boundary=None, axis=-1)
    return np.log(np.abs(spec) + 1.0e-7)


def convert(npz_file):
    npz = np.load(npz_file)
    x, y = npz['x'], npz['y']
    return {'raw': x, 'label': y, 'stft': log_stft(x)}


def save_h5(out_file, data):
    dtypes = {'raw': np.float64, 'label': np.int32, 'stft': np.float64}
    with h5py.File(out_file, 'w') as hf:
        grp = hf.create_group('data')
        for key, dtype in dtypes.items():
            grp.create_dataset(key, data=data[key], dtype=dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--npz_dir', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, required=True)
    args = parser.parse_args()

    npz_files = sorted(args.npz_dir.glob('*.npz'))
    if not npz_files:
        raise FileNotFoundError(f'no .npz files in {args.npz_dir}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i, npz_file in enumerate(npz_files, 1):
        out_file = args.out_dir / (npz_file.name[:6] + '.h5')
        save_h5(out_file, convert(npz_file))
        print(f'[{i}/{len(npz_files)}] {npz_file.name} -> {out_file.name}', flush=True)


if __name__ == '__main__':
    main()
