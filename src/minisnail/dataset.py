import os
import torch
import signal
import numpy as np
from torch.utils.data import Dataset, DataLoader
from minisnail.util import console
from minisnail.data_files import check_complete, check_paths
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
    if drop_last and len(dataset) < batch_size:
        raise ValueError(f"{data_path} has {len(dataset)} blocks, need a full batch of {batch_size}")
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
    """Read non-overlapping next-token blocks from a raw int32 stream."""
    def __init__(self, data_path: str, block_size: int = 128):
        """
        Args:
            data_path: np.int32 1d array
            block_size: context_length
        """
        super().__init__()
        self.block_size = block_size
        
        check_complete(data_path)
        if block_size < 1:
            raise ValueError("block_size must be positive")
        if os.path.getsize(data_path) < (block_size + 1) * np.dtype(np.int32).itemsize:
            raise ValueError(f"{data_path} needs at least {block_size + 1} tokens for one block")
        with open(data_path, "rb") as source:
            if source.read(6) == b"\x93NUMPY":
                raise ValueError(f"{data_path} must be a raw int32 pretraining stream")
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
        check_paths(input_path, labels_path)
        check_complete(input_path)
        check_complete(labels_path)
        self.input_ids = np.load(input_path, mmap_mode="r")
        self.labels = np.load(labels_path, mmap_mode="r")
        if self.input_ids.ndim != 2 or self.input_ids.shape != self.labels.shape:
            raise ValueError("SFT input_ids and labels must have matching [samples, length] shapes")
        if self.input_ids.dtype.kind not in "iu" or self.labels.dtype.kind != "i":
            raise ValueError("Expected integer input_ids and signed integer labels")

        # Older .npy files can contain truncated conversations with no target.
        # Check in chunks before random_split, without copying both data arrays.
        valid = np.empty(len(self.labels), dtype=bool)
        chunk_size = 8192
        for start in range(0, len(valid), chunk_size):
            rows = slice(start, start + chunk_size)
            # Training shifts labels by one. Position zero never contributes.
            labels = self.labels[rows, 1:]
            supervised = labels != -100
            if np.any(supervised & (labels != self.input_ids[rows, 1:])):
                raise ValueError("SFT labels must match input_ids at supervised positions")
            valid[rows] = supervised.any(axis=1)
        self.indices = np.flatnonzero(valid)
        self.skipped = len(valid) - len(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        row = self.indices[index]
        return (
            torch.tensor(self.input_ids[row], dtype=torch.long),
            torch.tensor(self.labels[row], dtype=torch.long),
        )
