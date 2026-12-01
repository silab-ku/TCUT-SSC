import pickle
import h5py
import torch

from pathlib import Path
from argparse import ArgumentParser

import numpy as np
import scipy as sp
from scipy import signal

from tqdm import tqdm

import matplotlib.pyplot as plt

from sklearn.metrics import f1_score as f1
from sklearn.metrics import cohen_kappa_score as kappa
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from sleep import fetch_dir

def ensemble(outputs):
    B, L, five = outputs.shape
    assert five == 5
    pred = np.zeros((B+L-1, five))
    for i in range(B):
        pred[i:i+L, :] += np.log(outputs[i,:,:]+1.0e-12)
    pred = np.argmax(pred, axis=-1)
    # EDFX-78
    # return pred+1
    # SHHS
    return pred

def update_mean(mean_prev, mean, count_prev, count):
    factor1 = count_prev / (count_prev + count)
    factor2 = count / (count_prev + count)
    mean_new = factor1 * mean_prev + factor2 * mean
    return mean_new

def f1_score(label, pred):
    score = f1(label, pred, average=None)
    return score

def mf1_score(label, pred):
    score = f1(label, pred, average='macro')
    return score

def kappa_score(label, pred):
    score = kappa(label, pred)
    return score

def build_args():
    parser = ArgumentParser()
    parser.add_argument("--exp_name", default="proposed2_gaussian2", type=str)
    parser.add_argument("--shift", default=4, type=int)
    parser.add_argument("--L", default=27, type=int)
    args = parser.parse_args()

    return args
    


def main(args):
    L = args.L
    shift = args.shift
    exp_name = args.exp_name
    mf1s = []

    #data_dir = Path("../preprocessed2/shhs1_nofilter_EEG_raw_norm_nfft129")
    #pred_dir = Path(f"logs/test/shhs/{exp_name}/L{L}/shift_{shift}")
    data_dir = fetch_dir("data_dir", "shhs")
    pred_dir = fetch_dir("log_dir") / f"test/shhs/{exp_name}/L{L}/shift_{shift}"
    

    preds = []
    labels = []
    num_labels = 0

    with open(pred_dir / ('predictions' + '.pkl'), 'rb') as f:
        result = pickle.load(f)['preds']
            
    for key, value in tqdm(result.items()):
        with h5py.File(data_dir / key, 'r') as hf:
            label = hf['data']['label'][()]

        pred = ensemble(value)
        preds.append(pred)
        labels.append(label)
        num_labels += len(label)

    preds = np.concatenate(preds, axis=0)
    labels = np.concatenate(labels, axis=0)

    acc = (preds == labels).sum() / len(labels) * 100
    cf1 = f1_score(labels, preds)
    mf1 = mf1_score(labels, preds)
    k = kappa_score(labels, preds)

    print('Acc: ', acc)
    print('CW-MF1: ', cf1)
    print('MF1: ', mf1)
    print('kappa: ', k)

    #print(np.array(cf1).mean())
    print('Num Label: ', num_labels)

if __name__ == "__main__":
    args = build_args()
    main(args)
    