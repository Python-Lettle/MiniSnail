"""Build aligned ChatML input_ids and assistant-only labels from JSONL."""

import argparse
from collections import Counter
from hashlib import blake2b
from itertools import islice
import json
from pathlib import Path
import random

import numpy as np
from jinja2 import TemplateError

from minisnail.data_files import staged_pair


NAME_REPLACEMENTS = [
    ("MiniMind", "MiniSnail"),
    ("minimind", "minisnail"),
    ("MINIMIND", "MINISNAIL"),
    ("jingyaogong", "Lettle"),
    ("gongjy", "Lettle"),
]

SYSTEM_PROMPTS = [
    "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
    "你是minisnail，一个小巧但有用的语言模型。",
    "你是一个专业的AI助手，请提供有价值的回答。",
    "你是minisnail，请尽力帮助用户解决问题。",
    "你是一个可靠的AI，请给出准确的回答。",
    "You are a helpful AI assistant.",
    "You are minisnail, a lightweight intelligent assistant.",
    "You are a friendly chatbot. Please answer the user's questions carefully.",
    "You are a knowledgeable AI. Try your best to provide accurate information.",
    "You are minisnail, a small but useful language model.",
]

EMPTY_THINK = "<think>\n\n</think>\n\n"


def _objects(value):
    """Accept JSON-encoded tool fields and legacy single function definitions."""
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(obj, dict) for obj in value):
        raise ValueError("Invalid tool definitions or calls")
    return value


def _conversation(sample, replace_names=False):
    turns = sample.get("conversations") if isinstance(sample, dict) else None
    if not isinstance(turns, list) or not turns:
        raise ValueError("Missing conversations")

    tools = sample.get("tools")
    messages = []
    for turn in turns:
        if not isinstance(turn, dict) or turn.get("role") not in ("system", "user", "assistant", "tool"):
            raise ValueError("Invalid role")
        role = turn["role"]
        content = turn.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ValueError("Invalid message content")
        if replace_names and role in ("system", "assistant"):
            for old, new in NAME_REPLACEMENTS:
                content = content.replace(old, new)
        message = {"role": role, "content": content}
        tools = tools or turn.get("tools") or (turn.get("function") if role == "user" else None)
        if role == "assistant":
            reasoning = turn.get("reasoning_content")
            if reasoning is not None:
                if not isinstance(reasoning, str):
                    raise ValueError("Invalid reasoning_content")
                message["reasoning_content"] = reasoning
            if turn.get("tool_calls"):
                calls = _objects(turn["tool_calls"])
                for call in calls:
                    function = call.get("function", call)
                    if not isinstance(function, dict) or not function.get("name") or "arguments" not in function:
                        raise ValueError("Malformed tool call")
                message["tool_calls"] = calls
            if not (content.strip() or reasoning or message.get("tool_calls")):
                raise ValueError("Empty assistant turn")
        messages.append(message)
    return messages, _objects(tools) if tools else None


def _encode_chat(tokenizer, messages, tools, keep_empty_think):
    """Separate the assistant header from its completion before BPE merges whitespace."""
    prompt = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False
    )
    header = tokenizer.bos_token + "assistant\n"
    eos = tokenizer.eos_token
    answers = [m for m in messages if m["role"] == "assistant"]
    if prompt.count(header) != len(answers):
        raise ValueError("Incompatible ChatML template")

    ids, labels = [], []

    def append(text, supervise=False):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        ids.extend(tokens)
        labels.extend(tokens if supervise else [-100] * len(tokens))

    # Input fields cannot contain ChatML delimiters (checked before rendering).
    for answer in answers:
        context, _, rest = prompt.partition(header)
        body, end, prompt = rest.partition(eos)
        if not end or tokenizer.bos_token in body:
            raise ValueError("Missing assistant EOS")
        if not keep_empty_think and not answer.get("reasoning_content"):
            body = body.removeprefix(EMPTY_THINK)
        if answer.get("tool_calls") and "<tool_call>" not in body:
            raise ValueError("Chat template dropped tool calls")
        append(context + header)
        append(body + end, supervise=True)
    if prompt:
        append(prompt)
    return ids, labels


def _read_jsonl(path, num_samples):
    with open(path, encoding="utf-8") as source:
        rows = (line for line in source if line.strip())
        for line in islice(rows, num_samples):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield None


def process(jsonl_path, tokenizer, max_length, output_dir, num_samples=None, *, seed=42, replace_names=False):
    if num_samples is not None and num_samples < 1:
        raise ValueError("num_samples must be positive")
    return _write_dataset(
        _read_jsonl(jsonl_path, num_samples), tokenizer, max_length, output_dir,
        source=jsonl_path, seed=seed, replace_names=replace_names,
    )


def _write_dataset(dataset, tokenizer, max_length, output_dir, *, source=None, seed=42, replace_names=False):
    if max_length < 2:
        raise ValueError("SFT max_length must be at least 2 for next-token prediction")
    if not tokenizer.bos_token or not tokenizer.eos_token or tokenizer.eos_token_id is None:
        raise ValueError("SFT ChatML requires BOS and EOS tokens")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rng = random.Random(seed)
    counts = Counter()
    seen = set()
    paths = [Path(output_dir) / name for name in ("sft_input_ids.npy", "sft_labels.npy")]
    with staged_pair(*paths, source=source) as staged:
        # Stream fixed-width records, then write standard .npy headers with the kept count.
        raw = [p.with_suffix(".raw") for p in staged]
        with raw[0].open("wb") as inputs, raw[1].open("wb") as targets:
            for sample in dataset:
                counts["total"] += 1
                try:
                    messages, tools = _conversation(sample, replace_names)
                    data = json.dumps([messages, tools], ensure_ascii=False, sort_keys=True)
                    if any(token and token in data for token in (
                        tokenizer.bos_token, tokenizer.eos_token, tokenizer.pad_token
                    )):
                        counts["reserved_marker"] += 1
                        continue
                    key = blake2b(data.encode(), digest_size=16).digest()
                    if key in seen:
                        counts["duplicate"] += 1
                        continue
                    if (messages[0]["role"] != "system" and not tools
                            and not any(m.get("tool_calls") for m in messages)
                            and rng.random() < 0.2):
                        messages.insert(0, {"role": "system", "content": rng.choice(SYSTEM_PROMPTS)})
                    ids, labels = _encode_chat(tokenizer, messages, tools, rng.random() < 0.2)
                except (ValueError, TypeError, TemplateError) as exc:
                    counts["invalid"] += 1
                    if counts["invalid"] <= 3:
                        print(f"Skipping sample {counts['total']}: {exc}")
                    continue

                if len(ids) > max_length:
                    counts["truncated"] += 1
                ids, labels = ids[:max_length], labels[:max_length]
                if not any(label != -100 for label in labels[1:]):
                    counts["no_target"] += 1
                    continue
                padding = max_length - len(ids)
                inputs.write(np.asarray(ids + [pad_id] * padding, dtype=np.int32).tobytes())
                targets.write(np.asarray(labels + [-100] * padding, dtype=np.int32).tobytes())
                seen.add(key)
                counts["kept"] += 1

        if not counts["kept"]:
            raise ValueError(f"No supervised SFT tokens. Check data, max_length and template: {dict(counts)}")
        for temp, path in zip(raw, staged):
            array = np.memmap(temp, dtype=np.int32, mode="r", shape=(counts["kept"], max_length))
            np.save(path, array)
            del array
            temp.unlink()
    print(f"SFT {dict(counts)} -> {paths[0]}, {paths[1]}")
    return counts


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", default="./data/sft_t2t_mini.jsonl")
    parser.add_argument("--tokenizer_root", default="./model/minimind")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--output_dir", default="./data")
    parser.add_argument("--num_samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replace_names", action="store_true", help="Rename MiniMind in system and assistant text")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_root, local_files_only=True)
    process(args.data_path, tokenizer, args.max_length, args.output_dir, args.num_samples,
            seed=args.seed, replace_names=args.replace_names)


if __name__ == "__main__":
    main()
