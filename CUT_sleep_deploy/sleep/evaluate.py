import torch
import pickle
import argparse
import pathlib
from argparse import ArgumentParser

import h5py
import numpy as np
from pytorch_lightning.metrics.metric import NumpyMetric, TensorMetric
from runstats import Statistics

from torch.distributed import ReduceOp
from sklearn.metrics import f1_score as f1 #, cohen_kappa_score

from scipy import signal

class DistributedMetricSum(TensorMetric):
    """Used for summing parameters across distr processes."""

    def __init__(self, name="DistributedMetricSum", *args, **kwargs):
        super().__init__(name=name, *args, **kwargs)

    def forward(self, x):
        return x.clone()

class ACC(NumpyMetric):
    """Calculates SSIM and aggregates by summing across distr processes."""

    def __init__(self, name="ACC", *args, **kwargs):
        super().__init__(name=name, *args, **kwargs)

    def forward(self, label, pred):
        return acc(label, pred)

class F1SCORE(NumpyMetric):

    def __init__(self, name='F1SCORE', *args, **kwargs):
        super().__init__(name=name, *args, **kwargs)

    def forward(self, label, pred, **kwargs):
        return f1_score(label, pred)

def acc(label, pred):
    corrects = (label == pred).sum()
    answers = pred.shape[0]
    acc = corrects / answers * 100
    return acc

def mse(target, output):
    result = ((target - output)**2).mean()
    return result

def f1_score(label, pred):
    score = f1(label, pred, average='macro')
    return score

    
def ensemble(outputs):
    B, L, five = outputs.shape
    assert five == 5
    pred = torch.zeros((B+L-1, five))
    for i in range(B):
        pred[i:i+L, :] += torch.log(outputs[i,:,:]+1.0e-12)
    pred = torch.argmax(pred, dim=-1)
    # EDFX-78
    # return pred+1
    # SHHS
    return pred

def val_aggregate(target):
    B, L = target.shape
    output = torch.cat([target[0, :L//2], target[:, L//2], target[-1, L//2+1:]], dim=0)
    return output

def save_predictions(outputs, pred_dir):
    with open(pred_dir, 'wb') as file:
        pickle.dump(outputs, file)

