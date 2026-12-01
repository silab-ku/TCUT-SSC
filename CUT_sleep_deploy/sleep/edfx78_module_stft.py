import pathlib
from argparse import ArgumentParser
from collections import defaultdict
from pickle import TRUE

import pickle

import numpy as np
import pytorch_lightning as pl
import torch
import torchvision
from pytorch_lightning import _logger as log
from torch.utils.data import DataLoader, DistributedSampler

from sleep import data_edfx78 as utils

import sleep
from sleep import evaluate
from sleep import EDFX78DatasetSTFT as SleepDataset
from sleep import EDFX78SubjectSampler as SubjectSampler
from sleep.evaluate import ensemble, val_aggregate, ACC, F1SCORE, DistributedMetricSum

import hashlib

class EDFX78ModuleSTFT(pl.LightningModule):
    def __init__(
        self,
        fold,
        data_path,
        cache_dir,
        exp_dir,
        exp_name,
        batch_size=32,
        num_workers=8,
        **kwargs,
    ):
        super().__init__()
        
        self.fold = fold
        self.data_path = data_path
        self.cache_dir = pathlib.Path(cache_dir)
        self.exp_dir = exp_dir
        self.exp_name = exp_name
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.L = kwargs['L']
        
        self.ACC = DistributedMetricSum(name='ACC')
        self.F1SCORE = DistributedMetricSum(name='F1SCORE')
        self.ValLoss = DistributedMetricSum("ValLoss")
        self.TimeCost = DistributedMetricSum("TimeCost")
        #self.TotExamples = DistributedMetricSum("TotExamples")
        #self.TotSliceExamples = DistributedMetricSum("TotSliceExamples")
        self.TotSubjects = DistributedMetricSum('TotSubjects')

        self.ACCNoEns = DistributedMetricSum(name='ACCNoEns')
        self.TotSlices = DistributedMetricSum(name='TotSlices')

    def _create_data_loader(self, data_transform, data_partition):
        fold = self.fold
        
        cache_file = self.cache_dir / f"L{self.L}" / f"dataset_cache_fold{self.fold}.pkl"

        with open(cache_file, 'rb') as f:
            examples_dict = pickle.load(f)
        train_examples = examples_dict['train']
        val_examples = examples_dict['val']
        test_examples = examples_dict['test']
        #mean = examples_dict['mean_time']
        #std = examples_dict['std_time']
        
        if data_partition == 'train':
            examples = train_examples
        elif data_partition == 'val':
            examples = val_examples
        else:
            examples = test_examples
        
        dataset = SleepDataset(data_transform, examples, self.fold, self.L, data_dir=self.data_path)
        #dataset = SleepDataset(data_transform, examples, mean, std, only_center=False)
        is_train = data_partition == 'train'
        
        # ensure that the entire volumes go to the same GPU in the ddp setting
        sampler = None
        if self.use_ddp:
            if is_train:
                sampler = DistributedSampler(dataset)
            else:
                sampler = SubjectSampler(dataset, shuffle=False)
        else:
            sampler = None
        
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=False, ###################################
            drop_last=is_train,
            sampler=sampler
        )
        
        return dataloader
    
    def train_data_transform(self):
        raise NotImplementedError
        
    def train_dataloader(self):
        train_loader = self._create_data_loader(
            self.train_data_transform(), data_partition='train'
        )
        return train_loader
    
    def val_data_transform(self):
        raise NotImplementedError
        
    def val_dataloader(self):
        val_loader = self._create_data_loader(self.val_data_transform(), data_partition='val')
        return val_loader
    
    def test_data_transform(self):
        raise NotImplementedError
        
    def test_dataloader(self):
        test_loader = self._create_data_loader(
            self.test_data_transform(), data_partition='test'
        )
        return test_loader
    
    def _visualize(self, val_attns):
        raise NotImplementedError

    def training_step(self, batch, batch_idx):
        raise NotImplementedError

    #def train_step_end(self, train_logs):
    #    train_step = self.global_step
    #    if train_step > 5000 and ((train_step % self.val_per_step) == (self.val_per_step - 1)):
    #        self.trainer.validate()
    #    return
        
    def validation_step_end(self, val_logs):
        device = val_logs['output'].device
        # move to CPU to save GPU memory
        val_logs = {key: value.cpu() for key, value in val_logs.items()}
        val_logs['device'] = device
        
        return val_logs
    
    def validation_epoch_end(self, val_logs):
        #print(len(val_logs))
        assert val_logs[0]['output'].ndim == 3
        device = val_logs[0]['device']
        
        # aggregate losses
        losses = []
        accs_no_ens = []
        outputs = defaultdict(list)
        targets = defaultdict(list)
        
        for val_log in val_logs:
            losses.append(val_log['val_loss'])
            accs_no_ens.append(val_log['val_acc'])
            for i, (fname, slice_ind) in enumerate(
                zip(val_log['fname'], val_log['slice'])
            ):
                if slice_ind not in [s for (s, _) in outputs[int(fname)]]:
                    outputs[int(fname)].append((int(slice_ind), val_log['output'][i]))
                    targets[int(fname)].append((int(slice_ind), val_log['target'][i]))
        tot_slices = len(losses)
        # handle aggregation for distributed case with pytorch_lightning metrics
        metrics = dict(val_loss=0, acc=0, f1=0, tot_subjects=0, tot_slices=tot_slices)
        for fname in outputs:
            output = ensemble(torch.stack([out for _, out in sorted(outputs[fname])])).numpy()
            target = val_aggregate(torch.stack([tgt for _, tgt in sorted(targets[fname])])).numpy()
            metrics['acc'] = metrics['acc'] + evaluate.acc(target, output)
            metrics['f1'] = metrics['f1'] + evaluate.f1_score(target, output)
            metrics['tot_subjects'] += 1
        
        metrics['acc'] = self.ACC(torch.tensor(metrics['acc']).to(device))
        metrics['f1'] = self.F1SCORE(torch.tensor(metrics['f1']).to(device))
        metrics['val_loss'] = self.ValLoss(torch.sum(torch.stack(losses)).to(device))
        metrics['acc_no_ens'] = self.ACCNoEns(torch.sum(torch.stack(accs_no_ens)).to(device))
        metrics['tot_subjects'] = self.TotSubjects(torch.tensor(metrics['tot_subjects']).to(device))
        metrics['tot_slices'] = self.TotSlices(torch.tensor(metrics['tot_slices']).to(device))
        
        tot_slices = metrics['tot_slices']
        tot_subjects = metrics['tot_subjects']

        log_metrics = {}
        for metric, values in metrics.items():
            if metric in ['acc', 'f1']:
                log_metrics[f'metrics/{metric}'] = values / tot_subjects
            elif metric == 'tot_subjects':
                log_metrics[f'metrics/{metric}'] = values
            elif metric == 'val_loss':
                log_metrics[metric] = values / tot_slices
            else:
                log_metrics[f'metrics/{metric}'] = values / tot_slices

        metrics = {}
        for metric, values in metrics.items():
            if metric in ['acc', 'f1']:
                metrics[metric] = values / tot_subjects
            elif metric == 'tot_subjects':
                metrics[metric] = values
            else:
                metrics[metric] = values / tot_slices
        #log_metrics = {
        #    f"metrics/{metric}": values / tot_subjects
        #    for metric, values in metrics.items()
        #}
        #log_metrics['tot_subjects'] = tot_subjects
        #metrics = {metric: values / tot_subjects for metric, values in metrics.items()}
        #metrics['tot_subjects'] = tot_subjects
        
        return dict(log=log_metrics, **metrics)
    
    def test_step_end(self, test_logs):
        device = test_logs['output'].device
        # move to CPU to save GPU memory
        test_logs = {key: value.cpu() for key, value in test_logs.items()}
        test_logs['device'] = device
        
        return test_logs

    def test_epoch_end(self, test_logs):
        assert test_logs[0]['output'].ndim == 3
        device = test_logs[0]['device']
        losses = []
        accs_no_ens = []
        outputs = defaultdict(list)
        targets = defaultdict(list)

        for test_log in test_logs:
            for i, (fname, slice_ind) in enumerate(
                zip(test_log['fname'], test_log['slice'])
            ):
                if slice_ind not in [s for (s, _) in outputs[int(fname)]]:
                    outputs[int(fname)].append((int(slice_ind), test_log['output'][i]))
                    targets[int(fname)].append((int(slice_ind), test_log['target'][i]))
        
        for fname in outputs:
            outputs[fname] = ensemble(torch.nn.functional.softmax(torch.stack([out for _, out in sorted(outputs[fname])]), dim=-1)).numpy()
   

        sleep.save_predictions(outputs, self.exp_dir / self.exp_name / 'predictions.pkl')
        
        return dict()

    def configure_optimizers(self):
        raise NotImplementedError

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser])
        
        parser.add_argument(
            '--fold', default=0, type=int,
        )
        
        # data arguments
        parser.add_argument(
            '--data_path', default=pathlib.Path('datasets/'), type=pathlib.Path
        )
        parser.add_argument(
            "--cache_dir", default=None, type=pathlib.Path
        )
        parser.add_argument(
            '--batch_size', default=16, type=int,
        )
        parser.add_argument(
            '--num_workers', default=8, type=int,
        )
        parser.add_argument(
            '--seed', default=42, type=int,
        )
        
        # logging params
        parser.add_argument(
            '--exp_dir', default=pathlib.Path('log'), type=pathlib.Path,
        )
        parser.add_argument(
            '--exp_name', default='my_experiment', type=str,
        )
        parser.add_argument(
            '--test_split', default='test', type=str,
        )
        
        return parser