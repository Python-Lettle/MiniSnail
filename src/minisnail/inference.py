"""Shared setup for the MiniSnail inference commands."""

import argparse
from pathlib import Path

from minisnail.checkpoint import load_checkpoint
from minisnail.config import SnailConfig
from minisnail.model import SnailModel, init_model
from minisnail.util import console


def parse_args(description: str, default_prompt: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config", default="config.json" if Path("config.json").is_file() else None,
        help="Config JSON (defaults to ./config.json if present)",
    )
    parser.add_argument(
        "--model-path", "--checkpoint", type=Path,
        help="Training checkpoint or model weights (default: checkpoint.pt in data.save_model_dir)",
    )
    parser.add_argument("--prompt", default=default_prompt, help="Input text")
    parser.add_argument("--device", help="Override system.device, e.g. cpu or cuda")
    parser.add_argument("--max-tokens", type=int, help="Maximum number of new tokens")
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("--prompt must not be empty")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    return args


def load_model(args: argparse.Namespace) -> SnailModel:
    config = SnailConfig.from_json(args.config) if args.config else SnailConfig()
    if args.device is not None:
        config.system.device = args.device
    if args.max_tokens is not None:
        config.generation.max_tokens = args.max_tokens

    path = args.model_path or Path(config.data.save_model_dir) / "checkpoint.pt"
    console.print("Loading model from", str(path), markup=False)
    state = load_checkpoint(path)
    model = init_model(config)
    model.load_state_dict(state.get("model_state_dict", state))
    return model.to(config.system.device).eval()
