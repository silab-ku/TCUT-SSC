"""Build the (file, slice_idx) caches that train.py / test.py read.

Two ways to decide which recordings go to train / val / test:
  * --split_file splits/<dataset>.json : the split used in the paper (reproduces the experiments).
  * --seed N                           : a new random subject-wise split.

Output (same layout as configs/paths.yaml cache_dir expects):
  shhs           : <cache_dir>/dataset_cache_{L}.pkl
  edfx78, edfx20 : <cache_dir>/L{L}/dataset_cache_fold{k}.pkl
Each cache is {'train': [...], 'val': [...], 'test': [...]} with entries
(pathlib.Path('<file name>'), slice_idx) for slice_idx in range(n_epochs - L + 1).

Random split defaults follow the paper's protocol:
  shhs   : recordings that contain all 5 stages; 100 for val; the rest 70% train / 30% test.
  edfx78 : 10-fold subject-wise CV; 7 val subjects per fold (both nights of a subject together).
  edfx20 : subjects 00-19 (Sleep-EDF-2013), leave-one-subject-out (20 folds); 4 val subjects per fold.

Examples:
  python make_cache.py --dataset shhs --split_file splits/shhs.json
  python make_cache.py --dataset edfx78 --seed 0 --save_split
"""
import argparse
import json
import pickle
import random
from pathlib import Path

import h5py
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent
PRESETS = {
    'shhs': dict(n_folds=1, n_val=100, train_ratio=0.7, require_all_stages=True, max_subject=None),
    'edfx78': dict(n_folds=10, n_val=7, train_ratio=None, require_all_stages=False, max_subject=None),
    'edfx20': dict(n_folds=20, n_val=4, train_ratio=None, require_all_stages=False, max_subject=19),
}


def config_path(dataset, key):
    """Read configs/paths.yaml (relative paths are relative to the repository root)."""
    cfg_file = REPO_ROOT / 'configs' / 'paths.yaml'
    if not cfg_file.is_file():
        raise FileNotFoundError(f'{cfg_file} not found. Copy configs/paths.example.yaml to configs/paths.yaml '
                                f'or pass --data_dir / --cache_dir.')
    with open(cfg_file) as f:
        path = Path(yaml.safe_load(f)[dataset][key]).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def read_labels(data_dir, names):
    labels = {}
    for name in names:
        with h5py.File(data_dir / name, 'r') as hf:
            labels[name] = hf['data']['label'][()]
    return labels


def subject_of(name):
    """Sleep-EDF file SC4ssN.h5 -> subject ss."""
    return int(name[3:5])


def random_split(dataset, data_dir, seed, preset):
    rng = random.Random(seed)
    names = sorted(p.name for p in data_dir.glob('*.h5'))

    if dataset == 'shhs':
        if preset['require_all_stages']:
            labels = read_labels(data_dir, names)
            names = [n for n in names if len(np.unique(labels[n])) == 5]
        rng.shuffle(names)
        val, rest = names[:preset['n_val']], names[preset['n_val']:]
        n_train = int(preset['train_ratio'] * len(rest))
        return [{'train': rest[:n_train], 'val': val, 'test': rest[n_train:]}]

    names = [n for n in names if n.startswith('SC')]
    if preset['max_subject'] is not None:
        names = [n for n in names if subject_of(n) <= preset['max_subject']]
    subjects = sorted({subject_of(n) for n in names})
    rng.shuffle(subjects)
    folds = [[int(s) for s in f] for f in np.array_split(subjects, preset['n_folds'])]

    def files(subj):
        return [n for n in names if subject_of(n) in set(subj)]

    splits = []
    for k, test_subj in enumerate(folds):
        rest = [s for s in subjects if s not in test_subj]
        random.Random(seed * 1000 + k).shuffle(rest)
        val_subj, train_subj = rest[:preset['n_val']], rest[preset['n_val']:]
        splits.append({'train': files(train_subj), 'val': files(val_subj), 'test': files(test_subj)})
    return splits


def build_cache(split, labels, L):
    cache = {}
    for part in ['train', 'val', 'test']:
        cache[part] = [(Path(name), s) for name in split[part] for s in range(len(labels[name]) - L + 1)]
    return cache


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, choices=list(PRESETS))
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--split_file', type=Path, help='use a fixed split, e.g. splits/shhs.json')
    g.add_argument('--seed', type=int, help='make a new random subject-wise split')
    p.add_argument('--L', type=int, default=27, help='sequence length (epochs per example)')
    p.add_argument('--data_dir', type=Path, help='default: configs/paths.yaml <dataset>.data_dir')
    p.add_argument('--cache_dir', type=Path, help='default: configs/paths.yaml <dataset>.cache_dir')
    p.add_argument('--n_folds', type=int, help='override the preset (edfx only)')
    p.add_argument('--n_val', type=int, help='override the preset (#recordings for shhs, #subjects for edfx)')
    p.add_argument('--train_ratio', type=float, help='override the preset (shhs only)')
    p.add_argument('--save_split', action='store_true', help='also write the random split as json into cache_dir')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()

    preset = dict(PRESETS[args.dataset])
    for key in ['n_folds', 'n_val', 'train_ratio']:
        if getattr(args, key) is not None:
            preset[key] = getattr(args, key)
    data_dir = args.data_dir or config_path(args.dataset, 'data_dir')
    cache_dir = args.cache_dir or config_path(args.dataset, 'cache_dir')

    if args.split_file:
        with open(args.split_file) as f:
            split_info = json.load(f)
        assert split_info['dataset'] == args.dataset, f'{args.split_file} is for {split_info["dataset"]}'
        splits = split_info['folds']
    else:
        splits = random_split(args.dataset, data_dir, args.seed, preset)

    all_names = sorted({n for s in splits for part in s.values() for n in part})
    missing = [n for n in all_names if not (data_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} files listed in the split are not in {data_dir}: {missing[:5]} ...')
    labels = read_labels(data_dir, all_names)

    if args.dataset == 'shhs':
        out_files = [cache_dir / f'dataset_cache_{args.L}.pkl']
    else:
        out_files = [cache_dir / f'L{args.L}' / f'dataset_cache_fold{k}.pkl' for k in range(len(splits))]
    existing = [f for f in out_files if f.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f'{existing[0]} exists (use --overwrite).')

    for split, out_file in zip(splits, out_files):
        overlap = set(split['train']) & set(split['test']) | set(split['val']) & set(split['test']) \
            | set(split['train']) & set(split['val'])
        assert not overlap, f'recordings in more than one partition: {sorted(overlap)[:5]}'
        cache = build_cache(split, labels, args.L)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, 'wb') as f:
            pickle.dump(cache, f)
        print(f'{out_file}: ' + ', '.join(f'{k} {len(split[k])} files / {len(v)} examples' for k, v in cache.items()))

    if args.seed is not None and args.save_split:
        split_out = cache_dir / f'split_{args.dataset}_seed{args.seed}.json'
        with open(split_out, 'w') as f:
            json.dump({'dataset': args.dataset, 'seed': args.seed, 'preset': preset, 'folds': splits}, f, indent=1)
        print(f'split saved to {split_out}')


if __name__ == '__main__':
    main()
