import logging
import pathlib
import pickle
import random
import torch.distributed as dist

import h5py
import numpy as np
from torch.utils.data import Dataset


from tqdm import tqdm


class SleepDataset(Dataset):
    def __init__(self, data_transform, examples, fold, L, data_dir=None):#, mean, std, L=21, only_center=False, transition=False):
        super().__init__()

        self.data_transform = data_transform
        self.examples = examples
        self.fold = fold
        self.L = L

        if data_dir is None:
            raise ValueError("data_dir is required (configs/paths.yaml)")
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
        
        with h5py.File(self.data_dir / pathlib.Path(str(file)).name, 'r') as hf:
            raw = hf['data']['raw'][slice_idx:slice_idx+self.L]
            stft = hf['data']['stft'][slice_idx:slice_idx+self.L]
            y = hf['data']['label'][slice_idx:slice_idx+self.L]
            
            #stft = None
        #raw = self.scaler.transform(raw)
        return self.data_transform(raw, stft, y, file.name, slice_idx)