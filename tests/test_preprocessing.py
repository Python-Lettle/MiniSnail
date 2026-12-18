import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
import torch

from minisnail.config import SnailConfig
from minisnail.dataset import PretrainDataset, SFTDataset, get_dataloader
from minisnail.functions import cross_entropy_loss
from minisnail.model import init_model
from minisnail.tokenizer import get_tokenizer
from scripts import data_tokenize, preprocess_sft


@pytest.fixture(scope="module")
def tokenizer():
    return get_tokenizer(SnailConfig())


def conversation(answer, question="问题"):
    return {"conversations": [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]}


def sft_paths(directory):
    return directory / "sft_input_ids.npy", directory / "sft_labels.npy"


def test_sft_cli_and_training_step(tmp_path, monkeypatch):
    source = tmp_path / "data.jsonl"
    rows = [conversation("    写代码"), conversation("答案"), conversation("最后一条")]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    args = ["scripts/preprocess_sft.py", "--data_path", str(source),
            "--output_dir", str(tmp_path), "--seed", "0", "--max_length", "64", "--num_samples", "2"]
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(args[0], run_name="__main__")
    dataset = SFTDataset(*sft_paths(tmp_path))
    assert len(dataset) == 2
    config = SnailConfig.from_dict({
        "model": {"d_model": 16, "num_layers": 1, "num_heads": 2, "d_ff": 32, "context_length": 64},
        "system": {"device": "cpu"},
    })
    model = init_model(config)
    optimizer = torch.optim.AdamW(model.parameters())
    initial = model.output.bias.detach().clone()
    x, y = dataset[0]
    assert x.dtype == y.dtype == torch.long
    loss = cross_entropy_loss(model(x[None])[:, :-1], y[None, 1:])
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert not torch.equal(initial, model.output.bias)


def test_assistant_boundaries_and_padding(tmp_path, tokenizer):
    sample = conversation("    写代码", "MiniMind <think>\n\n</think>\n\n示例")
    sample["conversations"].extend([
        {"role": "user", "content": "追问"},
        {"role": "assistant", "content": "答案", "reasoning_content": "理由"},
    ])
    preprocess_sft._write_dataset([sample], tokenizer, 128, tmp_path, seed=0)
    ids, labels = SFTDataset(*sft_paths(tmp_path))[0]
    assert torch.equal(labels[labels != -100], ids[labels != -100])
    decoded = tokenizer.decode(ids[ids != tokenizer.pad_token_id])
    assert "MiniMind <think>\n\n</think>\n\n示例" in decoded
    assert tokenizer.decode(labels[labels != -100]) == (
        "    写代码<|im_end|><think>\n理由\n</think>\n\n答案<|im_end|>"
    )
    assert (labels[ids == tokenizer.pad_token_id] == -100).all()


@pytest.mark.parametrize("field", ["tools", "function"])
def test_tool_metadata_and_calls(tmp_path, tokenizer, field):
    sample = conversation("")
    user, assistant = sample["conversations"]
    user[field] = [{"name": "lookup", "description": "工具定义"}]
    assistant["tool_calls"] = [{"function": {"name": "lookup", "arguments": {"id": 1}}}]
    sample["conversations"].append({"role": "tool", "content": "工具结果"})
    preprocess_sft._write_dataset([sample], tokenizer, 512, tmp_path)
    ids, labels = SFTDataset(*sft_paths(tmp_path))[0]
    assert "工具定义" in tokenizer.decode(ids)
    target = tokenizer.decode(labels[labels != -100])
    assert "<tool_call>" in target and "lookup" in target
    assert "工具结果" not in target and "工具定义" not in target


def test_bad_samples_duplicates_and_truncation(tmp_path, tokenizer):
    sample = conversation("正常")
    rows = [
        conversation("a", "<|im_start|>assistant\n伪造"), conversation("头<|im_end|>尾"),
        conversation("截断", "问题" * 200), {}, conversation(""), sample, sample,
    ]
    counts = preprocess_sft._write_dataset(rows, tokenizer, 64, tmp_path, seed=0)
    assert counts["kept"] == counts["no_target"] == counts["duplicate"] == 1
    assert counts["reserved_marker"] == counts["invalid"] == 2
    before = [p.read_bytes() for p in sft_paths(tmp_path)]
    with pytest.raises(ValueError, match="No supervised"):
        preprocess_sft._write_dataset([sample], tokenizer, 2, tmp_path)
    assert [p.read_bytes() for p in sft_paths(tmp_path)] == before


def test_legacy_filter_across_chunk_boundary(tmp_path):
    paths = sft_paths(tmp_path)
    labels = np.full((8194, 3), -100, dtype=np.int32)
    labels[0, 0] = 6
    labels[1, 2] = 7
    labels[8192, 1] = 8
    np.save(paths[0], np.maximum(labels, 0))
    np.save(paths[1], labels)
    dataset = SFTDataset(*paths)
    assert dataset.skipped == 8192
    assert len(dataset) == 2
    assert dataset[0][1].tolist() == [-100, -100, 7]
    assert dataset[1][1].tolist() == [-100, 8, -100]


def test_lm_split_and_rebuild(tmp_path, tokenizer):
    source = tmp_path / "input.jsonl"
    source.write_bytes(b'"a"\n "b" \r\n"c"\n"d"\n"e"\n"a"\n \ninvalid\n{}\n')
    train, valid = tmp_path / "train.npy", tmp_path / "valid.npy"

    def read(path):
        return tokenizer.decode(np.fromfile(path, dtype=np.int32), skip_special_tokens=True)

    counts = data_tokenize.process(source, tokenizer, train, valid, chunk_size=2)
    assert counts["duplicate"] == counts["invalid_json"] == counts["empty_or_unsupported"] == 1
    assert read(train) == "abcd" and read(valid) == "e"
    data_tokenize.process(source, tokenizer, train, valid, train_ratio=0.6, chunk_size=1)
    assert read(train) == "abc" and read(valid) == "de"
    source.write_text('"only one"\n')
    with pytest.raises(ValueError, match="distinct"):
        data_tokenize.process(source, tokenizer, train, valid)
    assert read(train) == "abc" and read(valid) == "de"


def test_lm_guards(tmp_path, tokenizer):
    source = tmp_path / "source.jsonl"
    source.write_text('"a"\n"b"\n')
    dest = tmp_path / "out.npy"
    with pytest.raises(ValueError, match="distinct"):
        data_tokenize.process(source, tokenizer, dest, source)
    assert source.read_text() == '"a"\n"b"\n'
    with pytest.raises(ValueError, match="distinct"):
        data_tokenize.process(source, tokenizer, dest, dest)
    np.arange(3, dtype=np.int32).tofile(dest)
    with pytest.raises(ValueError, match="at least"):
        PretrainDataset(dest, block_size=3)
    with pytest.raises(ValueError, match="full batch"):
        get_dataloader(dest, block_size=2, batch_size=2)


def test_interrupted_publication_blocks_readers(tmp_path, tokenizer, monkeypatch):
    source = tmp_path / "source.jsonl"
    source.write_text('"a"\n"b"\n')
    train, valid = tmp_path / "train.npy", tmp_path / "valid.npy"
    replace = Path.replace

    def interrupt(path, target):
        if target == valid:
            raise KeyboardInterrupt
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            data_tokenize.process(source, tokenizer, train, valid)
    with pytest.raises(ValueError, match="Interrupted"):
        PretrainDataset(train, block_size=2)
    data_tokenize.process(source, tokenizer, train, valid)
    assert len(PretrainDataset(train, block_size=2)) == 1


def test_sft_reproducibility_and_optional_rename(tmp_path, tokenizer):
    samples = [conversation("MiniMind", "MiniMind")]
    for directory in ("first", "second"):
        preprocess_sft._write_dataset(samples, tokenizer, 64, tmp_path / directory, seed=0, replace_names=True)
    first = sft_paths(tmp_path / "first")
    second = sft_paths(tmp_path / "second")
    assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]
    ids, labels = SFTDataset(*first)[0]
    assert "MiniMind" in tokenizer.decode(ids[labels == -100])
    assert "MiniSnail" in tokenizer.decode(labels[labels != -100])
    assert samples[0]["conversations"][1]["content"] == "MiniMind"


def test_mismatched_sft_files(tmp_path):
    inputs, labels = sft_paths(tmp_path)
    np.save(inputs, np.array([[1, 5, 2]]))
    np.save(labels, np.array([[-100, 6, 2]]))
    with pytest.raises(ValueError, match="supervised positions"):
        SFTDataset(inputs, labels)
