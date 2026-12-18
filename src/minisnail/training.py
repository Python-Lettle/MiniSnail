"""Shared training CLI and SwanLab experiment lifecycle."""

import argparse
import os
from pathlib import Path
import time

from minisnail.checkpoint import load_checkpoint
from minisnail.config import SnailConfig
from minisnail.util import console


def start_run(config: SnailConfig, stage: str, checkpoint: dict | None):
    settings = config.swanlab
    mode = os.getenv("SWANLAB_MODE", settings.mode)
    if mode == "disabled":
        return None

    import swanlab

    # A checkpoint from a different tracking provider starts a fresh experiment.
    run_id = checkpoint.get("swanlab_id") if checkpoint else None
    metadata = config.to_dict()
    metadata["swanlab"]["mode"] = mode
    metadata["stage"] = stage
    return swanlab.init(
        project=settings.project,
        workspace=settings.workspace,
        name=settings.experiment_name,
        job_type=stage,
        mode=mode,
        log_dir=settings.logdir,
        config=metadata,
        id=run_id,
        resume="allow" if run_id else None,
    )


def training_main(stage, train):
    parser = argparse.ArgumentParser(description=f"MiniSnail {stage.upper()} training")
    parser.add_argument("--config", "--config_path", help="Path to config JSON file")
    args = parser.parse_args()

    config_path = args.config or "config.json"
    if args.config or Path(config_path).is_file():
        config = SnailConfig.from_json(config_path)
        console.print(f"Loaded config from {config_path}")
    else:
        config = SnailConfig()
        console.print("Loaded default config")

    checkpoint = None
    if config.training.use_checkpoint:
        path = config.training.from_checkpoint
        if not path:
            parser.error("training.from_checkpoint is required when use_checkpoint is true")
        checkpoint = load_checkpoint(path)
        saved_stage = checkpoint.get("data_signature", {}).get("stage")
        if saved_stage and saved_stage != stage:
            parser.error(f"Cannot resume {stage} training from a {saved_stage} checkpoint")
        console.print(f"Loaded checkpoint from {path}, global_step: {checkpoint['global_step']}")

    run = start_run(config, stage, checkpoint)
    state = "crashed"
    try:
        if run is not None:
            console.print(f"SwanLab experiment ID: {run.id}")
        start = time.monotonic()
        train(config, run, checkpoint)
        state = "success"
        console.print(f"Training time: {time.monotonic() - start:.2f} seconds")
    except KeyboardInterrupt:
        state = "aborted"
        raise SystemExit(130) from None
    finally:
        if run is not None:
            run.finish(state=state)
