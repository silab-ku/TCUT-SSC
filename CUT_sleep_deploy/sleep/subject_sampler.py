import math

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler

class SHHSSubjectSampler(Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, seed=0):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError('Requires distributed package to be available')
            rank = dist.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.shuffle = shuffle
        self.seed = seed
        
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        
        # get all file names and split them based on number of processes
        self.all_volume_names = np.array(
            sorted(list({example[0] for example in self.dataset.examples}))
        )
        self.all_volumes_split = np.array_split(
            self.all_volume_names, self.num_replicas
        )
        
        # get slice indices for each file name
        indices = [list() for _ in range(self.num_replicas)]
        
        for i, example in enumerate(self.dataset.examples):
            sname = example[0]
            for rank in range(self.num_replicas):
                if sname in self.all_volumes_split[rank]:
                    indices[rank].append(i)
                    
        # need to send equal number of samples to each process - take the max
        self.num_samples = max([len(l) for l in indices])
        self.total_size = self.num_samples * self.num_replicas
        self.indices = indices[self.rank]
        
    def __iter__(self):
        if self.shuffle:
            # deterministically shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            ordering = torch.randperm(len(self.indices), generator=g).tolist()
            indices = list(np.array(self.indices)[ordering])
        else:
            indices = self.indices
            
        # add extra samples to match num_samples
        indices = indices + indices[: self.num_samples - len(indices)]
        assert len(indices) == self.num_samples
        
        return iter(indices)
    
    def __len__(self):
        return self.num_samples
    
    def set_epoch(self, epoch):
        self.epoch = epoch
        
class EDFX78SubjectSampler(Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, seed=0):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError('Requires distributed package to be available')
            rank = dist.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.shuffle = shuffle
        self.seed = seed
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        
        # get all file names and split them based on number of processes
        self.all_volume_names = np.array(
            sorted(list({example[0] for example in self.dataset.examples}))
        )
        self.all_volumes_split = np.array_split(
            self.all_volume_names, self.num_replicas
        )
        
        # get slice indices for each file name
        indices = [list() for _ in range(self.num_replicas)]
        
        for i, example in enumerate(self.dataset.examples):
            sname = example[0]
            for rank in range(self.num_replicas):
                if sname in self.all_volumes_split[rank]:
                    indices[rank].append(i)
        #print(indices)  
        # need to send equal number of samples to each process - take the max
        self.num_samples = max([len(l) for l in indices])
        self.total_size = self.num_samples * self.num_replicas
        self.indices = indices[self.rank]
        
    def __iter__(self):
        if self.shuffle:
            # deterministically shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            ordering = torch.randperm(len(self.indices), generator=g).tolist()
            indices = list(np.array(self.indices)[ordering])
        else:
            indices = self.indices
            
        # add extra samples to match num_samples
        #indices = indices + indices[: self.num_samples - len(indices)]
        
        if len(indices) < self.num_samples:
            indices = indices + indices[0:1] * (self.num_samples - len(indices))
        elif len(indices) == self.num_samples:
            pass
        else:
            assert 1 == 2
        
        #indices = indices + indices[: self.num_samples - len(indices)]
        #try:
        #    assert len(indices) == self.num_samples
        #except:
        #    indices = indices + indices[: self.num_samples - len(indices)]
        #    assert len(indices) == self.num_samples
        
        
        
        return iter(indices)
    
    def __len__(self):
        return self.num_samples
    
    def set_epoch(self, epoch):
        self.epoch = epoch