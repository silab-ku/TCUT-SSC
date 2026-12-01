from matplotlib import pyplot as plt

import pickle
import h5py
import torch

from pathlib import Path

import numpy as np

from argparse import ArgumentParser

from sklearn.metrics import f1_score as f1
from sklearn.metrics import cohen_kappa_score as kappa
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from sleep import fetch_dir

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

def build_args():
    parser = ArgumentParser()
    parser.add_argument("--exp_name", default="proposed2_gaussian2_pretrained", type=str)
    parser.add_argument("--shift", default=4, type=int)
    parser.add_argument("--L", default=27, type=int)
    args = parser.parse_args()
    
    return args
        

def main(args):
    L = args.L
    shift = args.shift
    exp_name = args.exp_name

    data_dir = fetch_dir("data_dir", "edfx78")
    pred_dir = fetch_dir("log_dir") / f"edfx78_test/{exp_name}/L{L}/shift_{shift}"
    
    acc_folds = 0.
    cf1_folds = 0.
    mf1_folds = 0
    k_folds = 0.

    global_preds = []
    global_labels = []

    for fold in range(10):
        preds = []
        labels = []
        num_labels = 0
        with open(pred_dir / (f'fold_{fold}/' + 'predictions/' f'fold_{fold}/' + 'predictions' + '.pkl'), 'rb') as f:
            result = pickle.load(f)['preds']

        for key, value in result.items():
            with h5py.File(data_dir / key, 'r') as hf:
                label = hf['data']['label'][()]
            #print(key)
            pred = ensemble(value)
            preds.append(pred)
            labels.append(label)
            num_labels += len(label)

        preds = np.concatenate(preds, axis=0)
        labels = np.concatenate(labels, axis=0)
        
        global_preds.append(preds)
        global_labels.append(labels)

        acc = (preds==labels).sum() / len(labels) * 100
        cf1 = np.array(f1_score(labels, preds))
        mf1 = mf1_score(labels, preds)
        k = kappa_score(labels, preds)
        
        print(f'Fold {fold}:')
        print(acc)
        print(cf1)
        print(mf1)
        print(k)
                
        #print(corrects / answers*100)
        #print(np.array(cf1).mean())
        print('Num Label: ', num_labels)

        acc_folds = acc_folds + acc
        cf1_folds = cf1_folds + cf1
        mf1_folds = mf1_folds + mf1
        k_folds = k_folds + k

    acc_folds = acc_folds / 10
    cf1_folds = cf1_folds / 10
    mf1_folds = mf1_folds / 10
    k_folds = k_folds / 10

    print("")
    print('Total: ')
    print('Acc: ', acc_folds)
    print('CWF1: ', cf1_folds)
    print('MF1: ', mf1_folds)
    print('Kappa: ', k_folds)


if __name__ == "__main__":
    args = build_args()
    main(args)
    