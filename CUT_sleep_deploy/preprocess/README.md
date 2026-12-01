# Preprocessing

These scripts build the `data_dir` folders in `configs/paths.yaml`: one `.h5` file per recording,
with `data/stft` (N, 129, 29), `data/label` (N,) and `data/raw` (N, 3000).
After they finish, run `make_cache.py` to build the train/val/test caches.

## SHHS (visit 1)

Download SHHS from NSRR (https://sleepdata.org/datasets/shhs). You need the EDF files
(`shhs1-<id>.edf`) and the Profusion annotations (`shhs1-<id>-profusion.xml`).

```bash
python preprocess/shhs/prepare_shhs.py \
    --edf_dir <dir with shhs1-*.edf> --xml_dir <dir with shhs1-*-profusion.xml> \
    --out_dir <shhs data_dir> --nprocs 8
```

- Requirements: `mne`, `scipy`, `h5py`, `numpy`.
- Skipped records: 71 with movement or unscored epochs, and 1 sampled at 250 Hz. 5793 records in,
  5721 files out.
  `make_cache.py --dataset shhs` then keeps only the records that contain all five stages (5397).
- The preprocessing follows Sors et al. (2018). The script's docstring describes each step.

## Sleep-EDF (SleepEDF-20 / SleepEDF-78)

Download the `sleep-cassette` folder of Sleep-EDF Expanded from PhysioNet
(https://physionet.org/content/sleep-edfx/). Both SleepEDF-20 and SleepEDF-78 read the same folder of
`.h5` files.

```bash
# 1) EDF -> npz: Fpz-Cz channel, 30-min wake margin around sleep, MOVE/UNK epochs removed
#    WARNING: --output_dir is deleted and re-created.
python preprocess/edfx/tinysleepnet/prepare_sleepedf.py \
    --data_dir <sleep-cassette dir> --output_dir <npz dir>
# 2) npz -> h5 with log-STFT
python preprocess/edfx/make_h5.py --npz_dir <npz dir> --out_dir <edfx data_dir>
```

- Step 1 requirements: `pyedflib`, `pandas`, `numpy`. Step 2 requirements: `scipy`, `h5py`.
- Step 1 is the same script that SleePyCo uses (`preprocess_utils/prepare_sleepedf.py`).

## Third-party code

| Path | Origin | License |
|---|---|---|
| `edfx/tinysleepnet/` | [TinySleepNet](https://github.com/akaraspt/tinysleepnet), commit 70f45cf | Apache License 2.0 (`edfx/tinysleepnet/LICENSE`) |

In `prepare_sleepedf.py`, `np.int` was changed to `np.int32` (NumPy >= 1.24). The header of that file
records the change. `logger.py` and `sleepstage.py` are unmodified.

The SHHS script is our own implementation. It does not include code from the Sors et al. repository.
