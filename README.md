# TCUT-SSC

Moogyeong Kim and Wonzoo Chung, "Automatic Sleep Stage Classification using Temporal Convolutional U-shaped Transformer with a Shift Segment Classifier", accepted to IEEE Journal of Biomedical and Health Informatics (IEEE-JBHI).

![](src/overview.png)

## Environment

Tested with Python 3.8 on 4 NVIDIA GeForce RTX 3090 GPUs and:

| Package | Version |
|---|---|
| torch / torchvision | 1.10.0 / 0.11.0 (CUDA 11.1) |
| pytorch-lightning | **0.8.5** (newer versions do not work) |
| numpy, scipy, h5py | 1.21.5, 1.8.0, 3.7.0 |
| einops, scikit-learn, pyyaml | 0.6.1, 1.0.2, 5.4.1 |
| tqdm, runstats, matplotlib, tensorboard | 4.63.1, 2.0.0, 3.5.2, 2.8.0 |
| mne | 1.1.0 (SHHS preprocessing) |
| pyedflib, pandas | Sleep-EDF preprocessing only (tested with pyedflib 0.1.42) |
## 1. Data

- **SHHS visit 1**: request access at [NSRR](https://sleepdata.org/datasets/shhs). You need the EDF
  files (`shhs1-<id>.edf`) and the Profusion annotations (`shhs1-<id>-profusion.xml`).
- **Sleep-EDF Expanded**: download the `sleep-cassette` folder from
  [PhysioNet](https://physionet.org/content/sleep-edfx/). It holds 153 recordings of 78 subjects.
  SleepEDF-78 uses all of them; SleepEDF-20 uses subjects 00-19.

Convert the raw files to `.h5` with the scripts in [`preprocess/`](preprocess/README.md):

```bash
# SHHS: 5793 records -> 5721 .h5 files
python preprocess/shhs/prepare_shhs.py --edf_dir <edf dir> --xml_dir <profusion xml dir> --out_dir <shhs data_dir>

# Sleep-EDF: EDF -> npz (TinySleepNet script; deletes and re-creates --output_dir) -> .h5
python preprocess/edfx/tinysleepnet/prepare_sleepedf.py --data_dir <sleep-cassette dir> --output_dir <npz dir>
python preprocess/edfx/make_h5.py --npz_dir <npz dir> --out_dir <edfx data_dir>
```

## 2. Configuration

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

Edit `configs/paths.yaml`. Relative paths are resolved from the repository root.

```yaml
shhs:
  data_dir: /path/to/shhs_h5          # output of prepare_shhs.py
  cache_dir: caches/shhs/spec
edfx78:
  data_dir: /path/to/edfx_h5          # output of make_h5.py
  cache_dir: caches/edfx78/spec
edfx20:
  data_dir: /path/to/edfx_h5          # same folder as edfx78
  cache_dir: caches/edfx20/spec
log_dir: logs                         # TensorBoard logs and test predictions
```

## 3. Splits and caches

`make_cache.py` lists every window of 27 consecutive epochs for the train, val and test sets.
To get the splits used in the paper, run:

```bash
python make_cache.py --dataset shhs   --split_file splits/shhs.json
python make_cache.py --dataset edfx78 --split_file splits/edfx78.json
python make_cache.py --dataset edfx20 --split_file splits/edfx20.json
```

| Dataset | Split in `splits/` |
|---|---|
| SHHS | Recordings with all five stages (5397): 3707 train / 100 val / 1590 test |
| SleepEDF-78 | 10-fold subject-wise cross-validation; 7 validation subjects per fold |
| SleepEDF-20 | Leave-one-subject-out (20 folds); 4 validation subjects per fold |

For a new random subject-wise split with the same protocol, use `--seed N` (add `--save_split` to store it as json).

## 4. Training

**SHHS**

```bash
cd experiments/shhs
bash script_train.sh          # python -u train.py --max_epochs 10
```

The checkpoint is saved to `experiments/shhs/checkpoints/shift_4/`.

**SleepEDF-78 / SleepEDF-20, initialized from SHHS** (the TCUT-SSC* rows in the paper)

```bash
mkdir -p experiments/edfx78/pretrained/shift_4
cp experiments/shhs/checkpoints/shift_4/<checkpoint>.ckpt experiments/edfx78/pretrained/shift_4/
# set ckpt=... in experiments/edfx78/script_train.sh to this file, then:
cd experiments/edfx78
bash script_train.sh          # all 10 folds; for SleepEDF-20 use experiments/edfx20 (20 folds)
```

Checkpoints are saved to `experiments/edfx78/checkpoints/L27/shift_4/fold_<k>/`.

## 5. Testing

```bash
cd experiments/shhs   && python test.py
cd experiments/edfx78 && bash script_test.sh    # python -u test.py --fold <k> --shift 4, all folds
cd experiments/edfx20 && bash script_test.sh
```

- `test.py` loads the checkpoint from the experiment's `checkpoints/...` folder. It takes the first
  file there, so keep exactly one `.ckpt` per folder.

## 6. Evaluation

Run from the repository root:

```bash
python evaluate_shhs.py
python evaluate_edfx78.py
python evaluate_edfx20.py
```

| Dataset | Acc. (%) | κ | MF1 (%) |
|---|---|---|---|
| SHHS | 88.4 | 0.838 | 81.9 |
| SleepEDF-78 (SHHS-pretrained) | 85.0 | 0.791 | 79.7 |
| SleepEDF-20 (SHHS-pretrained) | 88.1 | 0.838 | 83.0 |

## Citation
will be updated soon.
