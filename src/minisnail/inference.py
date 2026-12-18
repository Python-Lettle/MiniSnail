'''
Author: Lettle && 1071445082@qq.com
Date: 2026-12-17 16:34:59
LastEditors: Lettle && 1071445082@qq.com
LastEditTime: 2026-12-18 09:03:28
Copyright: MIT License
Description:
'''
"""Shared setup for the MiniSnail inference commands."""

import argparse
from pathlib import Path

import torch

from minisnail.checkpoint import load_checkpoint
from minisnail.config import SnailConfig
from minisnail.model import SnailModel, init_model
from minisnail.util import console


def parse_args(description: str, *, stage: str) -> argparse.Namespace:
    '''
        --config
        --model-path
        --prompt      not empty
        --device
        --max-tokens
    '''
    parser = argparse.ArgumentParser(description=description)
    parser.set_defaults(stage=stage)
    if stage == "sft":
        parser.add_argument("--context", action=argparse.BooleanOptionalAction, default=True,
                            help="Carry conversation history between turns (default: on)")
    parser.add_argument(
        "--config", default="config.json" if Path("config.json").is_file() else None,
        help="Config JSON (defaults to ./config.json if present)",
    )
    parser.add_argument(
        "--model-path", "--checkpoint", type=Path,
        help="Training checkpoint or model weights (default: stage-specific best, final, then checkpoint)",
    )
    parser.add_argument("--prompt", help="Run once instead of starting an interactive session")
    parser.add_argument("--device", help="Override system.device, e.g. cpu or cuda")
    parser.add_argument("--max-tokens", type=int, help="Maximum number of new tokens")
    args = parser.parse_args()
    if args.prompt is not None and not args.prompt.strip():
        parser.error("--prompt must not be empty")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    return args


def load_model(args: argparse.Namespace) -> SnailModel:
    config = SnailConfig.from_json(args.config) if args.config else SnailConfig()
    if args.device is not None:
        config.system.device = args.device
    elif config.system.device.startswith("cuda") and not torch.cuda.is_available():
        console.print("CUDA unavailable, using CPU.")
        config.system.device = "cpu"
    if args.max_tokens is not None:
        config.generation.max_tokens = args.max_tokens

    path = args.model_path
    if path is None:
        root = Path(config.data.save_model_dir)
        prefix = "sft" if args.stage == "sft" else "model"
        names = [f"{prefix}_best.pt", f"{prefix}_new.pt", "checkpoint.pt"]
        path = next((root / name for name in names if (root / name).is_file()), None)
        if path is None:
            raise SystemExit(f"No {args.stage} weights in {root}: {', '.join(names)}. Use --model-path.")
    console.print("Loading model from", str(path), markup=False)
    state = load_checkpoint(path)
    saved_stage = state.get("data_signature", {}).get("stage")
    if saved_stage and saved_stage != args.stage:
        raise SystemExit(f"Expected {args.stage} weights, got a {saved_stage} checkpoint.")
    model = init_model(config)
    model.load_state_dict(state.get("model_state_dict", state))
    return model.to(config.system.device).eval()


def prompts(prompt: str | None):
    """Yield a single literal prompt or read until the user exits."""
    if prompt is not None:
        yield prompt
        return
    console.print("输入 /exit 退出。")
    while True:
        try:
            line = input("User> ")
        except (EOFError, KeyboardInterrupt):
            return
        if line.strip() in ("/exit", "/quit"):
            return
        if line.strip():
            yield line
