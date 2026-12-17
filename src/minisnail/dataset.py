import os
import torch
import signal
import numpy as np
from torch.utils.data import Dataset, DataLoader
from minisnail.debug import console
from minisnail.checkpoint import EpochSampler


def _ignore_worker_interrupt(worker_id):
    # The training process saves a coherent checkpoint before shutting down workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

def get_dataloader(
    data_path: str,
    block_size: int = 128,
    batch_size: int = 32,
    num_workers: int | None = None,
    shuffle: bool = True,
    drop_last: bool = True,
    seed: int | None = None,
):
    if num_workers is None:
        num_workers = max(1, (os.cpu_count() or 4) // 2)

    dataset = PretrainDataset(data_path, block_size)
    sampler = EpochSampler(dataset, seed) if shuffle and seed is not None else None
    console.print(f"[DataLoader] num_samples: {len(dataset)}, num_workers={num_workers}, shuffle={shuffle}, drop_last={drop_last}")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
        worker_init_fn=_ignore_worker_interrupt if sampler is not None else None,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return dataloader

# ---------- PretrainDataset ----------

class PretrainDataset(Dataset):
    """
    Pre-training dataset based on one-dimensional token array.
    Randomly sample consecutive segments in __getitem__ to achieve true 'lazy loading'——
    It's not about pre dividing fixed samples, but randomly selecting a segment each time.
    """
    def __init__(self, data_path: str, block_size: int = 128):
        """
        Args:
            data_path: np.int32 1d array
            block_size: context_length
        """
        super().__init__()
        self.block_size = block_size
        
        # Loading in mmap mode will not read the entire file into memory
        self.data = np.memmap(data_path, dtype=np.int32, mode='r')
        
        # Calculate the number of available samples (non-overlapping chunks)
        # Each sample consists of block_size + 1 tokens, and the samples do not overlap with each other.
        self.num_samples = len(self.data) // (block_size + 1)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return a sample pair (x, y) based on the index.
        Take the index-th non-overlapping block as the index-th block, and select consecutive block_size + 1 tokens.
        During each epoch, each token is accessed exactly once. The shuffling function of DataLoader is responsible for randomizing the order.
        """
        # The starting position of the index-th non-overlapping block
        start = index * (self.block_size + 1)
        chunk = self.data[start:start + self.block_size + 1]

        # Convert to numpy array (because memmap slices return subviews)
        chunk = np.asarray(chunk, dtype=np.int64)

        # Construct x (input) and y (label, offset one bit to the right)
        x = torch.from_numpy(chunk[:-1].copy()).long()  # [block_size]
        y = torch.from_numpy(chunk[1:].copy()).long()   # [block_size]

        return x, y

# ---------- SFTDataset ----------

class SFTDataset(Dataset):
    def __init__(self, input_path, labels_path):
        self.input_ids = np.load(input_path)
        self.labels = np.load(labels_path)
        if self.input_ids.ndim != 2 or self.input_ids.shape != self.labels.shape:
            raise ValueError("SFT input_ids and labels must have matching [samples, length] shapes")

        # Older .npy files can contain truncated conversations with no target.
        # Check in chunks before random_split, without copying both data arrays.
        valid = np.empty(len(self.labels), dtype=bool)
        chunk_size = 8192
