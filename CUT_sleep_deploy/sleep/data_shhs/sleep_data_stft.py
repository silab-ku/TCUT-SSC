import logging
import pathlib
import pickle
import random
import torch.distributed as dist

import h5py
import numpy as np
import yaml
from torch.utils.data import Dataset


from tqdm import tqdm

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "paths.yaml"


def fetch_dir(key, dataset=None, config_file=DEFAULT_CONFIG, must_exist=True):
    config_file = pathlib.Path(config_file)
    if not config_file.is_file():
        raise FileNotFoundError(
            f"{config_file} not found. Copy {config_file.with_name('paths.example.yaml')}"
            f"to {config_file.name} and fill in the paths."
        )

    with open(config_file, "r") as f:
        config = yaml.safe_load(f)

    section = config if dataset is None else config.get(dataset, {})
    if key not in section:
        where = key if dataset is None else f"{dataset}.{key}"
        raise KeyError(f'"{where}" is missing in {config_file}.')

    path = pathlib.Path(section[key]).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path

    if must_exist and not path.exists():
        raise FileNotFoundError(f"Path {path} ({key} in {config_file}) does not exists.")
    return path


class SHHSDatasetSTFT(Dataset):
    def __init__(self, data_transform, examples, L=35, train=True, data_dir=None):
        super().__init__()

        self.data_transform = data_transform
        self.train = train
        
        if not train:
            temp = []
            for file, slice_idx in examples:
                if slice_idx == 0:
                    temp.append((file, slice_idx))
            examples = temp
        
        self.examples = examples
        
        
        self.L = L

        if data_dir is None:
            raise ValueError("data dir is required (configs/paths.yaml)")
        self.data_dir = pathlib.Path(data_dir)
        
    def __len__(self):
        return len(self.examples)
    

    def _normalize(self, X, mean, std):
        """
        Method for data normalization (Z-score normalization)
        """
        return (X-mean) / (std+1.0e-12)
    
    def __getitem__(self, idx):
        """
        Method to get item by index.
        
        Args:
            idx (int): The data index.
            
        Returns:
            X (numpy array): Sequence log-spectrogram.
            y-1 (numpy array): Sequence of labels, range from 0 to 4.
            file.name (pathlib.Path.name): Name of the file corresponds to the data.
            slice_idx (int): Index of the data.
        """
        file, slice_idx = self.examples[idx]
        
        with h5py.File(self.data_dir / file.name, 'r') as hf:
            #raw = hf['data']['raw'][slice_idx:slice_idx+self.L]
            if self.train:
                stft = hf['data']['stft'][slice_idx:slice_idx+self.L]
                y = hf['data']['label'][slice_idx:slice_idx+self.L]
            else:
                stft = hf['data']['stft'][:]
                y = hf['data']['label'][:]
            
            
            """
            #if slice_idx == 0:
            #    y = hf['data']['label'][slice_idx:slice_idx+self.L+1]
            #    y = np.concatenate([y[0:1], y], axis=0)
            #else:
            #    try:
            #        y = hf['data']['label'][slice_idx-1:slice_idx+self.L+1] # (L, 3000)
            #    except:
            #        y = hf['data']['label'][slice_idx-1:slice_idx+self.L]
            #        y = np.concatenate([y, y[-1:]], axis=0)
            #transition = (y[0:self.L] == y[1:self.L+1]) == (y[1:self.L+1] == y[2:self.L+2])
            #transition = 1 - transition
            #y = y[1:1+self.L]
            """
        #stft = self.scaler.transform(stft)
        return self.data_transform(stft, y, file.name, slice_idx)
        #return self.data_transform(stft, y, transition, file.name, slice_idx)
        