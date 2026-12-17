"""Split JSONL documents and encode both splits into raw int32 token streams."""

import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import blake2b
import json
import multiprocessing as mp
import os

import numpy as np
from tqdm import tqdm

from minisnail.data_files import staged_pair


def _text(record):
    if isinstance(record, str):
        return record
    if isinstance(record, dict):
        for field in ("text", "content", "s"):
            value = record.get(field)
            if isinstance(value, str) and value.strip():
                return value
        if isinstance(record.get("prompt"), str) and isinstance(record.get("answer"), str):
            return record["prompt"] + "\n" + record["answer"]
    return ""


def _documents(path, counts, fingerprint):
    """Both passes use the same valid documents, byte weights and ordering."""
    seen = set()
    with open(path, "rb") as source:
        for raw in source:
            fingerprint.update(raw)
            line = raw.strip()
            if not line:
                continue
            try:
                text = _text(json.loads(line))
            except (json.JSONDecodeError, UnicodeDecodeError):
                counts["invalid_json"] += 1
                continue
            if not text.strip():
                counts["empty_or_unsupported"] += 1
                continue
            key = blake2b(text.encode(), digest_size=16).digest()
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            counts["documents"] += 1
            yield text, len(line)


def _chunks(documents, total, target_bytes, chunk_size):
    # Keep whole documents together and always reserve the last one for validation.
    split = "train"
    train_bytes = 0
    texts = []
    for index, (text, size) in enumerate(documents, 1):
        if split == "train" and (train_bytes >= target_bytes or index == total):
            if texts:
                yield split, texts
                texts = []
            split = "valid"
        if split == "train":
            train_bytes += size
        texts.append(text)
        if len(texts) == chunk_size:
            yield split, texts
            texts = []
    if texts:
        yield split, texts


def _init_worker(tokenizer):
    global _tokenizer
    _tokenizer = tokenizer


def _encode_chunk(task):
    split, texts = task
    encoded = _tokenizer(texts, add_special_tokens=False, padding=False, truncation=False)
    ids = []
    for tokens in encoded["input_ids"]:
        if _tokenizer.bos_token_id is not None:
            ids.append(_tokenizer.bos_token_id)
        ids.extend(tokens)
        if _tokenizer.eos_token_id is not None:
            ids.append(_tokenizer.eos_token_id)
    return split, len(texts), np.asarray(ids, dtype=np.int32)


def process(data_path, tokenizer, train_output_path, valid_output_path, *,
            train_ratio=0.8, chunk_size=2000, num_workers=1):
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be strictly between 0 and 1")
    if chunk_size < 1 or num_workers < 1:
        raise ValueError("chunk_size and num_workers must be positive")

    counts = Counter()
    first = blake2b()
    second = blake2b()
    with staged_pair(train_output_path, valid_output_path, source=data_path) as (train, valid):
        total_bytes = sum(size for _, size in _documents(data_path, counts, first))
        total = counts["documents"]
        if total < 2:
            raise ValueError(f"Need at least two distinct non-empty documents: {dict(counts)}")

        documents = _documents(data_path, Counter(), second)
        tasks = _chunks(documents, total, total_bytes * train_ratio, chunk_size)
        workers = min(num_workers, (total - 1) // chunk_size + 2)
        with ExitStack() as stack:
            files = {"train": stack.enter_context(train.open("wb")),
                     "valid": stack.enter_context(valid.open("wb"))}
            progress = stack.enter_context(tqdm(total=total, desc="Encoding", unit="doc"))
            if workers == 1:
                _init_worker(tokenizer)
                results = map(_encode_chunk, tasks)
            else:
                pool = stack.enter_context(mp.Pool(workers, initializer=_init_worker, initargs=(tokenizer,)))
                results = pool.imap(_encode_chunk, tasks)
            for split, n, tokens in results:
                tokens.tofile(files[split])
                counts[f"{split}_documents"] += n
                counts[f"{split}_tokens"] += len(tokens)
                progress.update(n)

        if first.digest() != second.digest():
            raise ValueError("Input changed during preprocessing. Re-run with a stable source file.")
    print(f"Pretraining {dict(counts)}")
    return counts


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer_path", default="./model/minimind")
    parser.add_argument("--data_path", default="./data/pretrain_t2t_mini.jsonl")
    parser.add_argument("--train_output_path", default="./data/train_dataset.npy")
    parser.add_argument("--valid_output_path", default="./data/valid_dataset.npy")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--chunk_size", type=int, default=2000)
    parser.add_argument("--num_workers", type=int, default=mp.cpu_count())
    args = parser.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    process(args.data_path, tokenizer, args.train_output_path, args.valid_output_path,
            train_ratio=args.train_ratio, chunk_size=args.chunk_size, num_workers=args.num_workers)


if __name__ == "__main__":
    main()
