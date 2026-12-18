"""Deterministic sample order and shared LM/SFT checkpoint handling."""

from contextlib import contextmanager
import os
from pathlib import Path
import random
import signal
import tempfile
import threading

import numpy as np
import torch
from torch.utils.data import Sampler


class EpochSampler(Sampler[int]):
    """Regenerate an epoch independently of worker startup, prefetch and model RNG."""

    def __init__(self, dataset, seed):
        self.size = len(dataset)
        self.seed = seed
        self.set_epoch(0)

    def set_epoch(self, epoch, offset=0):
        if epoch < 0 or not 0 <= offset <= self.size:
            raise ValueError("Invalid epoch or sample offset")
        self.epoch = epoch
        self.offset = offset

    def __len__(self):
        return self.size - self.offset

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator)
        return iter(order[self.offset:].tolist())


def data_signature(stage, loader, config, paths):
    """Reject incompatible resumes without reading an entire memory-mapped corpus."""
    if len(loader) == 0:
        raise ValueError("Training DataLoader is empty")
    files = []
    for path in paths:
        stat = Path(path).stat()
        files.append((stat.st_size, stat.st_mtime_ns))
    return {
        "stage": stage,
        "sampler": "randperm-v1",
        "torch_version": str(torch.__version__),
        "seed": loader.sampler.seed,
        "samples": len(loader.dataset),
        "batch_size": loader.batch_size,
        "steps_per_epoch": len(loader),
        "drop_last": loader.drop_last,
        "context_length": config.model.context_length,
        "accumulation_steps": config.training.accumulation_steps,
        "amp_dtype": config.system.dtype if config.get_torch_dtype()[1] is not None else "float32",
        "files": files,
    }


def save_checkpoint(model, optimizer, global_step, run, out, *, signature, best_val_loss, current_lr,
                    scaler=None):
    # Never infer progress from the sampler iterator: workers may be many batches ahead.
    epoch, next_batch = divmod(global_step, signature["steps_per_epoch"])
    pending = global_step % signature["accumulation_steps"]
    np_kind, np_keys, *np_rest = np.random.get_state()
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else {},
        "global_step": global_step,
        "epoch": epoch,
        "next_batch": next_batch,
        "data_signature": signature,
        "swanlab_id": getattr(run, "id", None),
        "best_val_loss": float(best_val_loss),
        "current_lr": current_lr,
        "gradients": {
            name: p.grad for name, p in model.named_parameters()
            if pending and p.grad is not None
        },
        "python_rng": random.getstate(),
        "numpy_rng": (np_kind, np_keys.tolist(), *np_rest),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    }
    if not isinstance(out, (str, os.PathLike)):
        torch.save(state, out)
        return

    # Replace only after a complete write, preserving the previous checkpoint on failure.
    with tempfile.NamedTemporaryFile(dir=Path(out).parent, delete=False) as tmp:
        try:
            torch.save(state, tmp)
            tmp.close()
            os.replace(tmp.name, out)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def load_checkpoint(src):
    return torch.load(src, map_location="cpu", weights_only=True)


def restore_checkpoint(checkpoint, model, optimizer, signature, *, scaler=None):
    saved = checkpoint.get("data_signature")
    if saved is None:
        raise ValueError(
            "Legacy checkpoint lacks sample order metadata. Exact resume is impossible. "
            "Extract model_state_dict and use from_weight to start a new run."
        )
    # Earlier deterministic checkpoints used unscaled gradients.
    saved = {"amp_dtype": "float32", **saved}
    changed = [key for key in signature if signature[key] != saved.get(key)]
    if changed:
        raise ValueError(f"Checkpoint data order mismatch: {', '.join(changed)}")

    step = checkpoint["global_step"]
    cursor = divmod(step, signature["steps_per_epoch"])
    if step < 0 or cursor != (checkpoint["epoch"], checkpoint["next_batch"]):
        raise ValueError("Inconsistent checkpoint cursor")
    if step % signature["accumulation_steps"] and not checkpoint["gradients"]:
        raise ValueError("Missing accumulated gradients")

    scaler_state = checkpoint.get("scaler_state_dict", {})
    if bool(scaler_state) != (scaler is not None and scaler.is_enabled()):
        raise ValueError("Checkpoint GradScaler state does not match training precision")
    if scaler_state:
        scaler.load_state_dict(scaler_state)
        if checkpoint["gradients"]:
            # The last batch may have completed before interruption. In that case
            # unscale_ runs before the next forward, so initialize the scale now.
            scaler.scale(next(model.parameters()).new_zeros(()))

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    optimizer.zero_grad(set_to_none=True)
    for name, grad in checkpoint["gradients"].items():
        param = model.get_parameter(name)
        param.grad = grad.to(param)

    random.setstate(checkpoint["python_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    torch.set_rng_state(checkpoint["torch_rng"])
    if checkpoint["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return step


@contextmanager
def defer_interrupt():
    """A Ctrl+C during backward/AdamW must not checkpoint a partially applied batch."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGINT, request_stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if interrupted:
        raise KeyboardInterrupt
