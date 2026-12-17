'''
Author: Lettle && 1071445082@qq.com
Date: 2026-08-11 14:00:09
LastEditors: Lettle && 1071445082@qq.com
LastEditTime: 2026-12-17 15:47:31
Copyright: MIT License
Description: 
'''
import os
import random
import numpy as np
import torch
from rich.console import Console
console = Console()

def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def read_memmap_data(train_data_path: str | os.PathLike):
    '''
    Read the training dataset from disk.
    Args:
        train_data_path (str | os.PathLike): Path to the training dataset.
    Returns:
        np.memmap: The training dataset as a numpy memory-mapped array.
    '''
    return np.memmap(
        train_data_path,
        dtype=np.int32,
        mode="r",
    )