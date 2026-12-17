from minisnail.debug import console, DEBUG, LossMonitor
from minisnail.functions import cosine_schedule, cross_entropy_loss, optimizer_step
from minisnail.config import SnailConfig, DEFAULT_CONFIG
from minisnail.model import init_model
from minisnail.dataset import get_dataloader, PretrainDataset
from minisnail.data_files import check_paths
from minisnail.util import setup_seed
from minisnail.checkpoint import (
    data_signature, defer_interrupt, load_checkpoint, restore_checkpoint, save_checkpoint,
)
import torch
import os
import time
import random
import argparse
import wandb

def train_lm(config: SnailConfig = DEFAULT_CONFIG, wandb_run = None, checkpoint = None):
    setup_seed(config.system.seed)
    # 1. Prepare training parameters
    train_data_path = config.data.train_data_path
    valid_data_path = config.data.valid_data_path

    save_model_dir = config.data.save_model_dir
    os.makedirs(save_model_dir, exist_ok=True)
    
    device = torch.device(config.system.device)
    model_dtype, amp_dtype = config.get_torch_dtype()
    use_amp = amp_dtype is not None
    epochs: int = config.training.epochs
    valid_interval: int = config.training.valid_interval
    lr: float = config.training.lr
    betas: tuple[float, float] = config.training.betas
    weight_decay: float = config.training.weight_decay
    
    console.print("Training data path:", train_data_path)
    console.print("Validation data path:", valid_data_path)
    console.print("Save model dir:", save_model_dir)
    console.print("Epochs:", epochs)
    console.print("Valid interval:", valid_interval)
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
    console.print(f"Mixed precision (AMP): {amp_dtype if use_amp else 'disabled (fp32)'}")

    # 2. Create dataloaders (torch official DataLoader)
    check_paths(train_data_path, valid_data_path)
    train_loader = get_dataloader(
        train_data_path, block_size=context_length, batch_size=batch_size,
        seed=config.system.seed,
    )
    valid_dataset = PretrainDataset(valid_data_path, block_size=context_length)
    console.print(f"[Validation] num_samples: {len(valid_dataset)}")

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * epochs
    console.print(f"数据集大小: {len(train_loader.dataset)} 条, "
               f"每 epoch {steps_per_epoch} 步, "
               f"共 {epochs} epoch = {total_steps} 步")

    # 3. Create the model and optimizer
    model = init_model(config, device=device, dtype=model_dtype)
    if checkpoint is None and config.training.from_weight:
        model.load_state_dict(torch.load(config.training.from_weight, weights_only=False))
        console.print("[yellow]Loading model from weight:", config.training.from_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, eps=1e-8, weight_decay=weight_decay)

    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    # 4. Restore the last completed micro-batch, including any unstepped gradients.
    signature = data_signature("lm", train_loader, config, [train_data_path])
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
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                next_step = global_step + 1

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(inputs)
                    loss = cross_entropy_loss(logits, targets)

                with defer_interrupt():
                    updating = True
                    # Gradient accumulation: scale loss so gradients average correctly
                    scaler.scale(loss / accumulation_steps).backward()
                    has_pending_grads = True

                    # Learning rate scheduling (computed every iteration for logging)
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
                epoch_loss += loss.item()
                train_loss_monitor.add_loss(global_step, loss.item())

                # Wandb logging
                if wandb_run is not None:
                    wandb_run.log({
                        "train/loss": loss.item(),
                        "train/lr": current_lr,
                    }, step=global_step)

                # Print information
                if global_step % config.training.print_interval == 0:
                    console.print(f"Epoch [{epoch + 1}/{epochs}]")
                    console.print(f"Step {global_step}/{total_steps}")
                    console.print(f"Loss: {loss.item():.4f}")
                    console.print(f"{config.training.print_interval} Steps completed")
                    console.print("="*50)

                # ----------------------------------------
                #                Validate
                # ----------------------------------------
                if global_step % valid_interval == 0:
                    model.eval()
                    with torch.no_grad():
                        # 在整个验证集上随机采样，避免只验证数据集开头的一段
                        val_count = min(20, len(valid_dataset))
                        valid_indices = random.sample(range(len(valid_dataset)), val_count)
                        inputs_val = torch.stack([valid_dataset[i][0] for i in valid_indices]).to(device)
                        targets_val = torch.stack([valid_dataset[i][1] for i in valid_indices]).to(device)
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            val_logits = model(inputs_val)
                            val_loss_mean = cross_entropy_loss(val_logits, targets_val).item()
                        is_min_loss = valid_loss_monitor.add_loss(global_step, val_loss_mean)
                        console.print(f"VALID mean loss: {val_loss_mean:.4f}")

                        # Wandb logging
                        if wandb_run is not None:
                            wandb_run.log({
                                "valid/loss": val_loss_mean,
                            }, step=global_step)
                        if is_min_loss:
                            torch.save(model.state_dict(), os.path.join(save_model_dir, "model_best.pt"))
                    model.train()

            # Epoch end
            avg_epoch_loss = epoch_loss / max(epoch_steps, 1)
            epoch_time = (time.time() - epoch_start) / 60
            console.print(
                f"Epoch [{epoch + 1}/{epochs}] completed | "
                f"Average Loss: {avg_epoch_loss:.4f} | "
                f"Time: {epoch_time:.1f} min"
            )

    except (KeyboardInterrupt, Exception) as exc:
        if updating:
            # An exception inside backward/step may leave partial gradients or weights.
            raise
        save_checkpoint(
            model, optimizer, global_step, wandb_run, os.path.join(save_model_dir, "checkpoint.pt"),
            signature=signature, best_val_loss=valid_loss_monitor.min_loss, current_lr=current_lr,
            scaler=scaler,
        )
        console.print(f"Checkpoint saved at global_step {global_step} / {total_steps}")
        if not isinstance(exc, KeyboardInterrupt):
            raise
        return

    # Apply remaining accumulated gradients from the last partial accumulation cycle
    if has_pending_grads:
        optimizer_step(
            model, optimizer, scaler, current_lr, config.training.gradient_clip,
            correction=accumulation_steps / (global_step % accumulation_steps),
        )

    # 6. Save model
    final_path = os.path.join(save_model_dir, "model_new.pt")
    torch.save(model.state_dict(), final_path)
    console.print(f"Model saved to {final_path}")

    # 7. Loss curve
    if train_loss_monitor.losses:
        train_loss_monitor.finalize(save_path=os.path.join(save_model_dir, "train_loss_curve.png"))
    if valid_loss_monitor.losses:
        valid_loss_monitor.finalize(save_path=os.path.join(save_model_dir, "valid_loss_curve.png"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Language Model")
    parser.add_argument("--config", help="Path to config JSON file")
    args = parser.parse_args()

    # 1. Load configuration
    if args.config:
        config = SnailConfig.from_json(args.config)
        console.print(f"Loaded config from {args.config}")
    elif os.path.exists("config.json"):
        config = SnailConfig.from_json("config.json")
        console.print("Loaded config from default config.json")
    else:
        config = DEFAULT_CONFIG
        console.print("Loaded default config")

    # 2. Load checkpoint
    if config.training.use_checkpoint:
        checkpoint = load_checkpoint(config.training.from_checkpoint)
        console.print(f"Loaded checkpoint from {config.training.from_checkpoint}, global_step: {checkpoint['global_step']}, wandb_id: {checkpoint['wandb_id']}")
    else:
        checkpoint = None
    
    # 3. Start a new wandb run to track this script.
    if config.training.use_checkpoint:
        run = wandb.init(
            # Set the wandb entity where your project will be logged (generally your team name).
            entity=config.wandb.entity,
            # Set the wandb project where this run will be logged.
            project=config.wandb.project,
            # Track hyperparameters and run metadata.
            config=config,
            id=checkpoint['wandb_id'],
            resume="allow",
        )
        console.print(f"Resumed training from checkpoint, id: {run.id}")
    else:
        run = wandb.init(
            # Set the wandb entity where your project will be logged (generally your team name).
            entity=config.wandb.entity,
            # Set the wandb project where this run will be logged.
            project=config.wandb.project,
            # Track hyperparameters and run metadata.
            config=config,
        )
        console.print(f"Started new training, id: {run.id}")

    start_time = time.time()
    train_lm(config, run, checkpoint)
    end_time = time.time()

    console.print(f"Training time: {end_time - start_time:.2f} seconds")
    run.finish()
