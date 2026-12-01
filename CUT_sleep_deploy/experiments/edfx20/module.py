import hashlib
import os
from argparse import ArgumentParser
import h5py
from collections import defaultdict
from pathlib import Path

import numpy as np

import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.nn import functional as F

import sleep
from sleep.edfx20_module_stft import EDFX20ModuleSTFT
from sleep import transforms as T

#from sleep.models import DualSeqSleepCat as Model
#from sleep.models import DLCS3UNet as Model
from sleep.models import CUT2_attn_shift_segment_pwenc as CUTs3Dynamic

import time


class MyModelModule(EDFX20ModuleSTFT):
    def __init__(
        self,
        shift=4,
        raw_per_spec=2,
        lr=1.0e-4,
        alpha=0.5,
        betas=(0.95, 0.999),
        eps=1e-5,
        lr_step_size=40,
        lr_gamma=0.1,
        weight_decay=0.005,
        batch_size=32,  
        **kwargs,
    ):
        super().__init__(**kwargs)
        #self.raw_per_spec = raw_per_spec
        
        self.lr = lr
        self.alpha = alpha
        self.betas = betas
        self.eps = eps
        self.lr_step_size = lr_step_size
        self.lr_gamma = lr_gamma
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.shift = shift
        
        self.rec_loss = nn.L1Loss()
        #self.regularization = nn.L1Loss()
        self.seg_loss = nn.CrossEntropyLoss()
        #self.seg_loss = GDLLoss()
        
        self.model = CUTs3Dynamic()
        #self.unet = UNet()
        #self.classifier = BiTempClassifier()
        
        
    def forward(self, raw):
        logit = self.model(raw)
        return logit
    
    
    def training_step(self, batch, batch_idx):
        raw, label, _, _ = batch
        
        #B, L, dim = raw.shape # raw.shape = (B, L, 3000)
        
        #B, L, M, T = raw.shape # raw.shape = (B, L, 128, 29)
        #raw = raw.permute(0, 1, 3, 2).contiguous() # raw.shape = (B, L, 29, 128)
        
        B, L, T, M = raw.shape
        
        
        with torch.no_grad():
            is_flip = torch.rand(B, 1, 1, 1)
            is_flip = torch.where(is_flip < 0.5, torch.ones_like(is_flip), torch.zeros_like(is_flip)).type_as(raw)
            
            shift = torch.randint(-T//10, T//10+1, (B,))
            raw_flip = torch.stack(
                [torch.roll(raw[i, :, :, :].reshape(L*T, M), shifts=shift[i].item(), dims=[0]) for i in range(B)],
                dim=0
            ).reshape(B, L, T, M)
            
            raw_flip = torch.stack(
                [torch.flip(raw[i, :, :, :].reshape(L*T, M), dims=[0]) for i in range(B)],
                dim=0
            ).reshape(B, L, T, M).type_as(raw)
            label_flip = torch.stack([torch.flip(label[i], dims=[0]) for i in range(B)], dim=0).type_as(label)
            
            raw = is_flip * raw + (1. - is_flip) * raw_flip
            is_flip = is_flip.squeeze(-1).squeeze(-2)
            label = (is_flip * label + (1. - is_flip) * label_flip).type_as(label)
            
        raw = raw.detach()
        label = label.detach()
        self.model.train()
        logit = self.model(raw, train=True) # logit.shape = (B, L, T, 5)
        
        logits = self.model.seg_classifier(logit, shift=self.shift) # (2*shift+1, B, L, 5)
        
        labels = []
        for i in range(-self.shift, self.shift+1):
            labels.append(label + 0)
        labels = torch.stack(labels, dim=0)
        
        
        #loss = self.seg_loss(logits.reshape((2*self.shift+1)*B*L,5), labels.reshape((2*self.shift+1)*B*L,))
        loss = 0
        if self.shift == 0:
            loss = self.seg_loss(logits[0, ...].reshape(B*L, 5), labels[0, ...].reshape(B*L,))
        else:
            alpha = torch.tensor(0.1)
            tau = -torch.abs(torch.tensor([self.shift]))**2 / (2 * torch.log(alpha))
            deltas = torch.arange(-self.shift, self.shift+1)
            factors = torch.softmax(-deltas**2 / (2 * tau), dim=-1)
            factors = factors / factors[self.shift]
            for i in range(-self.shift, self.shift+1):
                loss = loss + factors[i] * self.seg_loss(logits[i, ...].reshape(B*L, 5), labels[i, ...].reshape(B*L,))
            

        
        prob = torch.softmax(logits[self.shift, :, :, :], dim=-1)
        pred = torch.argmax(prob, dim=-1)
        acc = (pred == label).sum() / (B*L) * 100
        
        #loss = loss_seg + 0.5 * loss_rec + 0.001 * loss_reg
        logs  = {'train/loss_seg':loss, 'train/acc': acc}
        #logs = {'train/loss_rec:': loss_rec, 'train/loss_seg': loss_seg, 'train/loss_reg': loss_reg, 'train/loss':loss, 'train/acc':acc}
        
        return dict(loss=loss, log=logs)
    
    def validation_step(self, batch, batch_idx):
        raw, label, fname, slice_ind = batch
        
        start_time = time.time()
        #B, L, dim = raw.shape # raw.shape = (B, L, 3000)
        #B, L, M, T = raw.shape # raw.shape = (B, L, 29, 128)
        #raw = raw.permute(0, 1, 3, 2).contiguous()
        
        B, L, T, M = raw.shape
        
        self.model.eval()
        output = self.model(raw, train=False)
        logit = self.model.seg_classifier(output, shift=0) # (1, B, L, 5)
        logit = logit.squeeze(0) # (B, L, 5)
        
        end_time = time.time()
        time_cost = torch.tensor(end_time - start_time).type_as(raw)
        
        loss = self.seg_loss(logit.reshape(B*L,5), label.reshape(B*L,))
        prob = torch.softmax(logit, dim=-1)
        pred = torch.argmax(prob, dim=-1)
        acc = (label == pred).sum() / (B*L) * 100
        
        fnumber = torch.zeros(len(fname), dtype=torch.long, device=raw.device)
        for i, fn in enumerate(fname):
            fnumber[i] = (
                int(hashlib.sha256(fn.encode('utf-8')).hexdigest(), 16) % 10 ** 12
            )
        return {
            'fname': fnumber,
            'slice': slice_ind,
            'output': prob,
            'target': label,
            'val_acc': acc,
            'val_loss': loss,
            'time_cost': time_cost
        }
    
    def test_step(self, batch, batch_idx):
        raw, label, fname, slice_ind = batch
        
        start_time = time.time()
        output = self(raw, psd)
        end_time = time.time()
        time_cost = torch.tensor(end_time - start_time).type_as(output)
        
        pred_0 = output[:, :, 0, :]
        pred_1 = output[:, :, 1, :]
        pred_2 = output[:, :, 2, :]

        B, L, _ = output.shape
        pred_0 = pred_0.reshape(B*L, 5)
        pred_1 = pred_1.reshape(B*L, 5)
        pred_2 = pred_2.reshape(B*L, 5)
        label = label.reshape(B*L,)
        
        loss = ((1/3) * self.loss(pred_0, label)) + ((1/3) * self.loss(pred_1, label) + ((1/3 * self.loss(pred_2, label))))
        
        fnumber = torch.zeros(len(fname), dtype=torch.long, device=output.device)
        for i, fn in enumerate(fname):
            fnumber[i] = (
                int(hashlib.sha256(fn.encode('utf-8')).hexdigest(), 16) % 10 ** 12
            )

        pred_0 = pred_0.reshape(B, L, 5)
        pred_1 = pred_1.reshape(B, L, 5)
        pred_2 = pred_2.reshape(B, L, 5)
        label = label.reshape(B, L)

            
        return {
            'fname': fnumber,
            'slice': slice_ind,
            'output': output,
            'target': label,
            'test_loss': loss,
            'time_cost': time_cost,
        }
    
    def configure_optimizers(self):
        optim = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay, eps=self.eps
        )
        #scheduler = torch.optim.lr_scheduler.StepLR(
        #    optim, step_size=1, gamma=0.3, last_epoch=-1, verbose=False
        #)
        return [optim]#, [scheduler]
        
        
    def train_data_transform(self):
        return DataTransform(mode='train')####)
            
    def val_data_transform(self):
        return DataTransform(mode='val')###)
    
    def test_data_transform(self):
        return DataTransform(mode='test')###)
    
    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser = EDFX20ModuleSTFT.add_model_specific_args(parser)
        
        # network params
        parser.add_argument('--masking', default='identity', type=str)
        
        # training params (opt)
        parser.add_argument('--shift', default=0, type=int)
        parser.add_argument('--lr', default=1e-4, type=float)
        parser.add_argument('--alpha', default=0.5, type=float)
        parser.add_argument('--lr_step_size', default=40, type=int)
        parser.add_argument('--lr_gamma', default=0.1, type=float)
        parser.add_argument('--weight_decay', default=0.0, type=float)
        
        return parser
    
class DataTransform(object):
    def __init__(self, mode='train'):
        self.mode = mode

    def __call__(self, raw, psd, label, fname, slice_ind):
        #raw = raw.astype(np.float32)
        #psd = psd.astype(np.float32)
        psd = psd.astype(np.float32)
        #raw = T.to_tensor(raw)# *0.1
        label = T.to_tensor(label).to(torch.long)
        psd = T.to_tensor(psd)
        psd = psd.permute(0, 2, 1).contiguous()
        ######### Clamping ############
        #psd = torch.clamp(psd, min=-9.0, max=9.0) # L, F, T
        #raw = torch.clamp(raw, min=-9.0, max=9.0) # L, T
        
        #psd = psd.permute(0, 2, 1).contiguous()
        
        return (
            psd,
            label,
            fname,
            slice_ind
        )
