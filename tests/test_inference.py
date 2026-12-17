import runpy
import sys

import pytest
import torch

from minisnail.config import SnailConfig
from minisnail.model import init_model
from minisnail.tokenizer import get_tokenizer


@pytest.mark.parametrize("weight_format", ["checkpoint", "state_dict"])
@pytest.mark.parametrize(
    "script, expected",
    [
        ("runs/run_lm.py", "Generated Text:\n问答"),
        ("runs/run_sft.py", "Response:\n答"),
    ],
)
def test_inference_command(script, expected, weight_format, tmp_path, monkeypatch, capsys):
    config = SnailConfig.from_dict({
        "model": {"num_layers": 1, "num_heads": 2, "d_model": 16, "d_ff": 32},
        "data": {"save_model_dir": str(tmp_path)},
        "generation": {"top_k": 1, "max_tokens": 2},
    })
    config_path = tmp_path / "config.json"
    config.to_json(config_path)

    # Force a known next token so both commands can run without trained weights.
    model = init_model(config)
    (answer_id,) = get_tokenizer(config).encode("答")
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
        model.output.bias[answer_id] = 1

    args = [
        script, "--config", str(config_path), "--device", "cpu",
        "--prompt", "问", "--max-tokens", "1",
    ]
    if weight_format == "checkpoint":
        torch.save({"model_state_dict": model.state_dict()}, tmp_path / "checkpoint.pt")
    else:
        weights = tmp_path / "weights.pt"
        torch.save(model.state_dict(), weights)
        args.extend(["--model-path", str(weights)])

    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(script, run_name="__main__")
    assert f"Prompt:\n问\n{expected}\n" in capsys.readouterr().out
