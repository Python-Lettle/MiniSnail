import os
import time
import torch
from torch.utils.data import DataLoader, random_split

from minisnail.debug import console, LossMonitor
from minisnail.functions import cosine_schedule, cross_entropy_loss, optimizer_step
from minisnail.util import setup_seed
from minisnail.training import training_main
from minisnail.checkpoint import (
    EpochSampler, data_signature, defer_interrupt, restore_checkpoint, save_checkpoint,
)
from minisnail.config import SnailConfig
from minisnail.dataset import SFTDataset
from minisnail.model import init_model

@torch.no_grad()
def evaluate(model, valid_loader, device, amp_dtype=None):
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    try:
        for input_ids, labels in valid_loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(input_ids)
                shift_labels = labels[:, 1:]
                loss = cross_entropy_loss(logits[:, :-1, :], shift_labels, reduction="sum")

            total_loss += loss.item()
            total_tokens += shift_labels.ne(-100).sum().item()

        if total_tokens == 0:
            raise ValueError("Validation set has no supervised tokens")

        return total_loss / total_tokens

    finally:
        model.train()

def train_sft(config: SnailConfig, run=None, checkpoint: dict | None = None):
    setup_seed(config.system.seed)
    # 1. Prepare training parameters
    input_ids_path = config.data.input_ids_path
    labels_path = config.data.labels_path
    save_model_dir = config.data.save_model_dir
    os.makedirs(save_model_dir, exist_ok=True)

    device = torch.device(config.system.device)
    model_dtype, amp_dtype = config.get_torch_dtype()
    use_amp = amp_dtype is not None
    epochs: int = config.training.epochs
    lr: float = config.training.lr
    betas: tuple[float, float] = config.training.betas
    weight_decay: float = config.training.weight_decay

    console.print(f"Mixed precision (AMP): {amp_dtype if use_amp else 'disabled (fp32)'}")
    
    console.print("Input ids path:", input_ids_path)
    console.print("Labels path:", labels_path)
    console.print("Save model dir:", save_model_dir)
    console.print("Epochs:", epochs)
    console.print("Device:", device)
    console.print("lr:", lr)
    console.print("betas:", betas)
    console.print("weight_decay:", weight_decay)

    vocab_size: int = config.model.vocab_size
    context_length: int = config.model.context_length
    d_model: int = config.model.d_model
    num_layers: int = config.model.num_layers
    num_heads: int = config.model.num_heads
    d_ff: int = config.model.d_ff
    rope_theta: float = config.model.rope_theta
    batch_size: int = config.training.batch_size
    accumulation_steps: int = config.training.accumulation_steps

    console.print("vocab_size:", vocab_size)
    console.print("context_length:", context_length)
    console.print("d_model:", d_model)
    console.print("num_layers:", num_layers)
    console.print("num_heads:", num_heads)
    console.print("d_ff:", d_ff)
    console.print("rope_theta:", rope_theta)
    console.print("batch_size:", batch_size)
    console.print("accumulation_steps:", accumulation_steps)

    # 2. Load datasets
    dataset = SFTDataset(input_ids_path, labels_path)
    if dataset.input_ids.shape[1] > context_length:
        raise ValueError(
            f"SFT sequence length exceeds context_length={context_length}. "
            f"Re-run preprocessing with --max_length {context_length}"
        )
    if dataset.skipped:
        console.print(f"Skipped {dataset.skipped} SFT rows with no supervised tokens")

    if len(dataset) < 2:
        raise ValueError("SFT needs at least 2 samples with supervised tokens for training and validation")

    valid_size = max(1, int(len(dataset) * 0.02))
    train_size = len(dataset) - valid_size

    train_data, valid_data = random_split(
        dataset,
        [train_size, valid_size],
        generator=torch.Generator().manual_seed(config.system.seed),
    )

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        sampler=EpochSampler(train_data, config.system.seed),
        generator=torch.Generator().manual_seed(config.system.seed),
        num_workers=0,
        drop_last=False,
    )

    valid_loader = DataLoader(
        valid_data,
        batch_size=batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(config.system.seed),
        num_workers=0,
        drop_last=False,
    )

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * epochs
    console.print(f"数据集大小: {len(dataset)} 条, 其中训练集 {len(train_data)} 条, 验证集 {len(valid_data)} 条"
               f"每 epoch {len(train_loader)} 步, "
               f"共 {epochs} epoch = {total_steps} 步")

    # 3. Create the model and optimizer
    model = init_model(config, device=device, dtype=model_dtype)
    if checkpoint is None and config.training.from_weight:
        model.load_state_dict(torch.load(config.training.from_weight, weights_only=False))
        console.print("[yellow]Loading model from weight:", config.training.from_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, eps=1e-8, weight_decay=weight_decay)

    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    # 4. Restore the last completed micro-batch, including any unstepped gradients.
    signature = data_signature("sft", train_loader, config, [input_ids_path, labels_path])
    # Filtering can change the split even when rounding leaves train_size unchanged.
    if dataset.skipped:
        signature["skipped_sft_rows"] = dataset.skipped
    train_loss_monitor = LossMonitor(title="Train Loss Monitor", show_stats=False)
    valid_loss_monitor = LossMonitor(title="Valid Loss Monitor", show_stats=False)
    global_step = 0
    current_lr = lr
    if checkpoint is not None:
        global_step = restore_checkpoint(checkpoint, model, optimizer, signature, scaler=scaler)
        if global_step > total_steps:
            raise ValueError("Checkpoint exceeds configured number of training steps")
        valid_loss_monitor.min_loss = checkpoint["best_val_loss"]
        current_lr = checkpoint["current_lr"]

    start_epoch, resume_batch = divmod(global_step, steps_per_epoch)
    console.print(f"Starting at epoch {start_epoch}, batch {resume_batch}")
    has_pending_grads = global_step % accumulation_steps != 0
    updating = False
    interval = config.training.checkpoint_interval

    def save_progress(filename):
        save_checkpoint(
            model, optimizer, global_step, run, os.path.join(save_model_dir, filename),
            signature=signature, best_val_loss=valid_loss_monitor.min_loss, current_lr=current_lr,
            scaler=scaler,
        )
        console.print(f"Saved {filename} at global_step {global_step} / {total_steps}")

    model.train()

    # 5. Train the model
    try:
        for epoch in range(start_epoch, epochs):
            console.print(f"\n{'='*40}")
            console.print(f"Epoch [{epoch + 1}/{epochs}]")
            console.print(f"{'='*40}")

            epoch_loss = 0.0
            epoch_steps = 0
            epoch_start = time.time()

            offset = resume_batch * batch_size if epoch == start_epoch else 0
            train_loader.sampler.set_epoch(epoch, offset)
            for input_ids, labels in train_loader:
                input_ids, labels = input_ids.to(device), labels.to(device)
                next_step = global_step + 1

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(input_ids)
                    loss = cross_entropy_loss(logits[:, :-1, :], labels[:, 1:])
                epoch_loss += loss.item()
                # console.print(f"Loss: {loss.item():.4f}")

                with defer_interrupt():
                    updating = True
                    # Gradient accumulation: scale loss so gradients average correctly
                    scaler.scale(loss / accumulation_steps).backward()
                    has_pending_grads = True

                    # Learning rate scheduler (computed every step for logging)
                    current_lr = cosine_schedule(
                        next_step,
                        max_learning_rate=config.scheduler.max_learning_rate,
                        min_learning_rate=config.scheduler.min_learning_rate,
                        warmup_iters=config.scheduler.warmup_iters,
                        cosine_cycle_iters=config.scheduler.cosine_cycle_iters,
                    )

                    if next_step % accumulation_steps == 0:
                        optimizer_step(model, optimizer, scaler, current_lr, config.training.gradient_clip)
                        has_pending_grads = False

                    global_step = next_step
                    updating = False

                epoch_steps += 1
                train_loss_monitor.add_loss(global_step, loss.item())

                if run is not None:
                    run.log({
                        "train/loss": loss.item(),
                        "train/lr": current_lr,
                    }, step=global_step)

                # Print information
                if global_step % config.training.print_interval == 0:
                    console.print(f"Epoch [{epoch + 1}/{epochs}]")
                    console.print(f"Step {global_step}/{total_steps}")
                    console.print(f"Loss: {loss.item():.4f}")
                    console.print(f"LR: {current_lr:.2e}")
                    console.print("="*50)

                # ----------------------------------------
                #                Validate
                # ----------------------------------------
                if global_step % config.training.valid_interval == 0:
                    model.eval()
                    with torch.no_grad():
                        val_loss_mean = evaluate(model, valid_loader, device, amp_dtype)
                        is_min_loss = valid_loss_monitor.add_loss(global_step, val_loss_mean)
                        console.print(f"VALID mean loss: {val_loss_mean:.4f}")

                        if run is not None:
                            run.log({"valid/loss": val_loss_mean}, step=global_step)

                        # Save best model
                        if is_min_loss:
                            torch.save(model.state_dict(), os.path.join(save_model_dir, "sft_best.pt"))
                            console.print(f"[green]New best model saved (valid loss: {val_loss_mean:.4f})")
                    model.train()

                # Include validation results and any gradients awaiting an optimizer step.
                if interval and global_step % interval == 0:
                    save_progress("sft_checkpoint.pt")

            # Epoch end
            avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
            epoch_time = (time.time() - epoch_start) / 60
            console.print(
                f"Epoch [{epoch + 1}/{epochs}] completed | "
                f"Average Loss: {avg_epoch_loss:.4f} | "
                f"Time: {epoch_time:.1f} min"
            )

    except (KeyboardInterrupt, Exception):
        if updating:
            # An exception inside backward/step may leave partial gradients or weights.
            raise
        save_progress("checkpoint.pt")
        raise

    # Apply remaining accumulated gradients from the last partial accumulation cycle
    if has_pending_grads:
        optimizer_step(
            model, optimizer, scaler, current_lr, config.training.gradient_clip,
            correction=accumulation_steps / (global_step % accumulation_steps),
        )

    # 6. Save final model
    final_path = os.path.join(save_model_dir, "sft_new.pt")
    os.makedirs(save_model_dir, exist_ok=True)
    torch.save(model.state_dict(), final_path)
    console.print(f"Model saved to {final_path}")

    # 7. Loss curve
    if train_loss_monitor.losses:
        train_loss_monitor.finalize(save_path=os.path.join(save_model_dir, "train_loss_curve.png"))
    if valid_loss_monitor.losses:
        valid_loss_monitor.finalize(save_path=os.path.join(save_model_dir, "valid_loss_curve.png"))


if __name__ == "__main__":
    training_main("sft", train_sft)
