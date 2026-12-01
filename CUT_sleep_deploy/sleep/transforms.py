import numpy as np
import torch

def to_tensor(data):
    if np.iscomplexobj(data):
        data = np.stack((data.real, data.img), axis=-1)
    return torch.from_numpy(data)

def tensor_to_np(data):
    if data.shape[-1] == 2:
        return tensor_to_complex_np(data)
    else:
        return data.numpy()

def tensor_to_complex_np(data):
    data = data.numpy()
    
    return data[..., 0] + 1j * data[..., 1]

def normalize(data, mean, stddev, eps=0.0):
    return (data - mean) / (stddev + eps)