import os
import sys
import argparse
from argparse import ArgumentParser
import pickle
import h5py
from tqdm import tqdm
import pathlib
from pathlib import Path
from datetime import timedelta
from collections import defaultdict

sys.path.append('../../')

import numpy as np

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.nn.parallel import DistributedDataParallel

import torch.distributed as dist
import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')

from pytorch_lightning import Trainer

from module import MyModelModule, DataTransform

from sleep import EDFX78DatasetSTFT as SleepDataset
from sleep import fetch_dir#, SleepDataset


from sleep.models import CUT2_attn_shift_segment_pwenc as Model


L = 27

class DummyModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.model = Model(**kwargs)
        #self.register_buffer('weight', torch.zeros(5))

    def forward(self, raw):
        return self.model(raw)
    


def main(rank, world_size, nprocs, test_examples_split, fold, args):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '24378'
    dist.init_process_group('nccl', rank=rank, world_size=world_size, timeout=timedelta(hours=2))
    
    #gpus = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    #gpu = int(gpus[rank])
    torch.cuda.set_device(rank)
    
    checkpoint_path = list(Path(f'checkpoints/L{L}/shift_{args.shift}/fold_{fold}').iterdir())[0]
    
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    
    model = DummyModel()
    model.load_state_dict(ckpt['state_dict'])
    model.to(rank)
    model = DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=False)
    model.eval()
    
    transform = DataTransform(mode='test')
    
    test_subjects = test_examples_split[rank]
    
    
    dataset = SleepDataset(transform, test_subjects, fold, L=L, data_dir=args.data_path)
    
    test_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=6)
    
    preds = defaultdict(list)
    preds_ens = defaultdict(list)
    labels = dict()

    #if rank == 0:
    print(f"Rank {rank} Start test loop")
    #count = 0
    corrects = 0
    answers = 0
    if rank == 0:
        for raw, label, fname, slice_idx in tqdm(test_loader):
            with torch.no_grad():
                raw = raw[:, :, :].to(rank)
                #psd = psd.permute(0, 1, 3, 2).contiguous()
                #psd = psd[:, :, :, :].to(rank)
                output = model(raw)
                
                #output = output.mean(dim=2)
                #output = model.module.model.seg_classifier(output.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
                output = model.module.model.seg_classifier(output, shift=0)
                output = output.squeeze(0)

                ps = nn.functional.softmax(output.detach(), dim=-1)
                pred = ps.cpu().numpy()

                corrects += (label.cpu().numpy() == pred.argmax(axis=-1)).sum()
                answers += label.shape[0] * label.shape[1]
                for i in range(len(fname)):
                    preds[fname[i]].append((int(slice_idx[i]), pred[i]))
                    #stps[fname[i]].append((int(slice_idx[i]), stp[i]))
    
    
    else:
        for raw, label, fname, slice_idx in test_loader:
            with torch.no_grad():
                raw = raw[:, :, :].to(rank)
                #psd = psd.permute(0, 1, 3, 2).contiguous()
                #psd = psd[:, :, :, :].to(rank)
                output = model(raw)
                
                #output = output.mean(dim=2)
                #output = model.module.model.seg_classifier(output.permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous()
                output = model.module.model.seg_classifier(output, shift=0)
                output = output.squeeze(0)

                ps = nn.functional.softmax(output.detach(), dim=-1)
                pred = ps.cpu().numpy()
                
                corrects += (pred.argmax(axis=-1)==label.cpu().numpy()).sum()
                answers += label.shape[0] * label.shape[1]
                for i in range(len(fname)):
                    preds[fname[i]].append((int(slice_idx[i]), pred[i]))
                    #stps[fname[i]].append((int(slice_idx[i]), stp[i]))

    print(f'rank {rank} ended test loop.')
    
    dist.barrier()

    if rank == 0:
        for key in tqdm(preds.keys()):
            preds[key].sort()
            preds[key] = [value for idx, value in preds[key]]
            preds_ens[key] = np.stack(preds[key], axis=0)#ensemble(np.stack(preds[key], axis=0))
            #stps_ens[key] = np.stack(stps[key], axis=0)
    else:
        for key in preds.keys():
            preds[key].sort()
            preds[key] = [value for idx, value in preds[key]]
            preds_ens[key] = np.stack(preds[key], axis=0)
            #stps_ens[key] = np.stack(stps[key], axis=0)
    
    for k in range(world_size):
        if k == rank:
            save_predictions(preds_ens, args.exp_dir / ('predictions/' + 'fold_' + str(args.fold)))
        dist.barrier()
    print(f'rank: {rank}, num_label: {answers}, no ens acc: {(100*(corrects / answers)):.2f} %')
    
    dist.barrier()
    """
    if rank == 0:
        with open('log.out', 'rb') as f:
            log = pickle.load(f)
        
        log.append(args.fold)
    
        with open('log.out', 'wb') as f:
            pickle.dump(log, f)
    """
    return

def save_predictions(preds, save_dir):
    """Merge this rank's predictions into predictions.pkl. The file is removed before mp.spawn,
    so anything already in it comes from lower ranks of the same run (subjects must not overlap)."""
    os.makedirs(save_dir, exist_ok=True)
    pred_file = Path(save_dir) / 'predictions.pkl'
    merged = {}
    if pred_file.exists():
        with open(pred_file, 'rb') as f:
            merged = pickle.load(f)['preds']
    overlap = set(merged) & set(preds)
    assert not overlap, f'subjects predicted twice: {sorted(overlap)[:5]}'
    merged.update(preds)
    with open(pred_file, 'wb') as f:
        pickle.dump({'preds': merged}, f)


    

def devide_by_subject(test_examples, world_size):
    """Split test examples by subject across ranks. Recomputed from the dataset cache every run (no files)."""
    subject_names = list(dict.fromkeys(name for name, _ in test_examples))  # unique, cache order
    per_rank = len(subject_names) // world_size
    rank_of = {}
    for rank in range(world_size):
        end = len(subject_names) if rank == world_size - 1 else (rank + 1) * per_rank
        for name in subject_names[rank * per_rank:end]:
            rank_of[name] = rank
    examples_split = [[] for _ in range(world_size)]
    for name, slice_idx in test_examples:
        examples_split[rank_of[name]].append((name, slice_idx))
    return examples_split

        
    
def build_args():
    data_path = fetch_dir('data_dir', "edfx20")
    cache_dir = fetch_dir("cache_dir", "edfx20")
    logdir = fetch_dir("log_dir", must_exist=False)
    
    
    parent_parser = ArgumentParser(add_help=False)
    
    parser = MyModelModule.add_model_specific_args(parent_parser)
    parser = Trainer.add_argparse_args(parser)
    
    config = dict(
        lr=1.0e-4,
        shift=0,
        alpha=0.5,
        betas=(.95, .999),
        eps=1e-5,
        lr_step_size=40,
        lr_gamma=1.0,
        weight_decay=0.005,
        data_path=data_path,
        cache_dir=cache_dir,
        exp_dir=logdir,
        exp_name=f'edfx20_test/proposed2_gaussian2_pretrained/L{L}',
        batch_size=32,
        resume_from_checkpoint=None,
        fold=-1,
    )
    parser.set_defaults(**config)
    
    args = parser.parse_args()
    
    return args

if __name__ == '__main__':
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    #os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    
    args = build_args()
    logdir = args.exp_dir / (str(args.exp_name) + f'/shift_{args.shift}' + '/fold_' + str(args.fold))
    setattr(args, 'default_root_dir', logdir)
    setattr(args, 'exp_dir', logdir)
    # Directory to save the model checkpoints
    fold = args.fold
    assert args.fold >= 0
    print("fold: ", fold)


    with open(args.cache_dir / f"L{L}" / f"dataset_cache_fold{fold}.pkl", "rb") as f:
        data_dict = pickle.load(f)
    test_examples = data_dict["test"]

    n_recordings = len({name for name, _ in test_examples})
    world_size = min(torch.cuda.device_count(), n_recordings)
    assert world_size > 0
    nprocs = world_size
    print('World Size: ', world_size)
    
    #############################
    
    #############################
    #setattr(args, 'fold', fold)
    
    with open(args.cache_dir / f"L{L}" / f"dataset_cache_fold{fold}.pkl", 'rb') as f:
        data_dict = pickle.load(f)
    test_examples = data_dict['test']
    #mean = data_dict['mean_time']
    #std = data_dict['std_time']
    test_examples_split = devide_by_subject(test_examples, world_size)


    pred_file = args.exp_dir / 'predictions' / f'fold_{fold}' / 'predictions.pkl'

    if pred_file.exists():
        pred_file.unlink()
    mp.spawn(main,
        args=(world_size, nprocs, test_examples_split, fold, args),
        nprocs=nprocs, join=True)
    
    with open(pred_file, 'rb') as f:
        saved = set(pickle.load(f)['preds'])
    expected = {Path(str(n)).name for n, _ in test_examples}
    assert saved == expected, f'predictions cover {len(saved)} / {len(expected)} test recordings'
    