"""SHHS visit 1: EDF + Profusion XML -> h5 files read by this repository.

Follows the SHHS preprocessing of Sors et al. (2018), "A convolutional neural network for sleep stage
scoring from raw single-channel EEG", Biomedical Signal Processing and Control 42, 107-114, in the form
used for the paper's experiments. 

Per record (shhs1-<id>.edf, shhs1-<id>-profusion.xml) -> <out_dir>/<id>.h5:
  1. EEG channel "EEG" (C4-A1, 125 Hz) in microvolts; 30-s stages from the <SleepStage> list.
  2. Skipped: any stage above 5 (movement / unscored), EDF length not matching the hypnogram,
     sampling rate other than 125 Hz, missing channel.  (SHHS-1: 5793 records -> 5721 written.)
  3. Whole-night FFT resampling to 100 Hz (scipy.signal.resample), cut into 3000-sample epochs.
  4. Leading-wake trimming, see `n_leading_epochs_to_drop`.
  5. Labels 0 W, 1 N1, 2 N2, 3 N3 (R&K stages 3 and 4), 4 REM.
  6. data/raw    (N, 3000)     float32
     data/label  (N,)          int16
     data/stft   (N, 129, 29)  float32  log(|STFT(raw)| + 1e-7); Hamming window of 200 samples,
                                        100-sample overlap, 256-point FFT, no padding.
make_cache.py --dataset shhs further keeps only records that contain all five stages (5397).

Usage:
    python prepare_shhs.py --edf_dir <dir with shhs1-*.edf> --xml_dir <dir with shhs1-*-profusion.xml> \
        --out_dir <shhs data_dir>
"""
import os

os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import re
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import mne
import numpy as np
from scipy import signal

SRC_FS = 125.0
FS = 100
EPOCH_SEC = 30
EPOCH_LEN = EPOCH_SEC * FS
CHANNEL = 'EEG'


class SkipRecord(Exception):
    pass


def load_eeg(edf_file):
    raw = mne.io.read_raw_edf(edf_file, include=[CHANNEL], preload=True, verbose='ERROR')
    if raw.ch_names != [CHANNEL]:
        raise SkipRecord(f'channel {CHANNEL} not found')
    if raw.info['sfreq'] != SRC_FS:
        raise SkipRecord(f"sampling rate {raw.info['sfreq']} Hz")
    return raw.get_data()[0] * 1e6


def load_stages(xml_file):
    text = Path(xml_file).read_text()
    if re.findall(r'<EpochLength>(\d+)</EpochLength>', text) != [str(EPOCH_SEC)]:
        raise SkipRecord('epoch length is not 30 s')
    return np.array([int(s) for s in re.findall(r'<SleepStage>(\d+)</SleepStage>', text)])


def n_leading_epochs_to_drop(stages):
    """Number of epochs removed from the start of the night (raw R&K stages, before merging).

    The Sors et al. code is meant to cap pre-/post-sleep wake at the size of the second largest
    class. As released, it (a) decides whether to trim by looking at the *epoch* whose index equals
    the position of the largest class count, (b) never counts morning wake, and (c) takes the first
    run of consecutive wake epochs. The net effect, reproduced here because the training data was
    built with it: drop max(0, first_wake_run - second_largest_count) epochs from the start.
    """
    _, counts = np.unique(stages, return_counts=True)
    if counts.size < 2:
        raise ValueError('a single stage in the whole record')
    if stages[int(np.argmax(counts))] != 0:
        return 0
    second_largest = int(np.sort(counts)[-2])
    wake = np.flatnonzero(stages == 0)
    breaks = np.flatnonzero(np.diff(wake) > 1)
    if breaks.size == 0:
        raise ValueError('all wake epochs form one block')
    first_wake_run = int(breaks[0]) + 1
    return max(0, first_wake_run - second_largest)


def process_record(edf_file, xml_file):
    eeg = load_eeg(edf_file)
    stages = load_stages(xml_file)
    src_epoch_len = int(EPOCH_SEC * SRC_FS)
    if eeg.size % src_epoch_len or eeg.size // src_epoch_len != stages.size:
        raise SkipRecord('EDF length does not match the hypnogram')
    if stages.max() > 5:
        raise SkipRecord(f'stage labels {np.unique(stages).tolist()}')

    epochs = signal.resample(eeg, stages.size * EPOCH_LEN).reshape(stages.size, EPOCH_LEN)
    start = n_leading_epochs_to_drop(stages)
    epochs, stages = epochs[start:], stages[start:]
    labels = np.select([stages == 4, stages == 5], [3, 4], stages)

    raw = epochs.astype(np.float32)
    _, _, spec = signal.stft(raw, fs=FS, window='hamming', nperseg=200, noverlap=100, nfft=256,
                             padded=False, boundary=None, axis=-1)
    return {'raw': raw, 'label': labels.astype(np.int16),
            'stft': np.log(np.abs(spec) + 1.0e-7).astype(np.float32)}


def save_h5(out_file, data):
    tmp = out_file.with_name(out_file.name + '.tmp')
    with h5py.File(tmp, 'w') as hf:
        grp = hf.create_group('data')
        for key in ('raw', 'label', 'stft'):
            grp.create_dataset(key, data=data[key])
    os.replace(tmp, out_file)


def _worker(job):
    record_id, edf_file, xml_file, out_dir = job
    out_file = out_dir / f'{record_id}.h5'
    if out_file.exists():
        return record_id, 'exists', ''
    try:
        data = process_record(edf_file, xml_file)
    except (SkipRecord, FileNotFoundError) as e:
        return record_id, 'skipped', f'{type(e).__name__}: {e}'
    except ValueError as e:
        return record_id, 'error', f'ValueError: {e}'
    save_h5(out_file, data)
    return record_id, 'saved', f'{len(data["label"])} epochs'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--edf_dir', type=Path, required=True)
    parser.add_argument('--xml_dir', type=Path, required=True)
    parser.add_argument('--out_dir', type=Path, required=True)
    parser.add_argument('--nprocs', type=int, default=8)
    args = parser.parse_args()

    edf_files = sorted(args.edf_dir.glob('shhs1-*.edf'))
    if not edf_files:
        raise FileNotFoundError(f'no shhs1-*.edf files in {args.edf_dir}')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for edf_file in edf_files:
        record_id = edf_file.stem[len('shhs1-'):]
        jobs.append((record_id, edf_file, args.xml_dir / f'shhs1-{record_id}-profusion.xml', args.out_dir))

    status_count, t0 = {}, time.time()
    with Pool(args.nprocs) as pool, open(args.out_dir / 'prepare_log.tsv', 'a') as log:
        for i, (record_id, status, msg) in enumerate(pool.imap_unordered(_worker, jobs), 1):
            status_count[status] = status_count.get(status, 0) + 1
            log.write(f'{record_id}\t{status}\t{msg}\n')
            if i % 200 == 0 or i == len(jobs):
                print(f'[{i}/{len(jobs)}] {status_count} {time.time() - t0:.0f}s', flush=True)
    print('done', status_count)


if __name__ == '__main__':
    main()
