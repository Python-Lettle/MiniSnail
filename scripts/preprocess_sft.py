"""
SFT 数据预处理：将 jsonl 对话数据批量 tokenize，保存为 .npy 文件。
输出：
    ./data/sft_input_ids.npy   → shape: [num_samples, max_length]，内容为 input_ids
    ./data/sft_labels.npy      → shape: [num_samples, max_length]，内容为 labels（-100 mask）
"""

import os
import argparse
import random
import numpy as np

# ============================================================
# 名称替换规则（关键词过滤）
# 每条数据流入时自动替换，将 MiniMind 相关内容改为自定义名称
# ============================================================
NAME_REPLACEMENTS = [
    ("MiniMind", "MiniSnail"),
    ("minimind", "minisnail"),
    ("MINIMIND", "MINISNAIL"),
    ("jingyaogong", "Lettle"),
    ("gongjy", "Lettle"),
]

# 需要替换文本内容的对话字段
_TEXT_FIELDS = {"content", "reasoning_content", "system"}


def apply_name_filter(conversations):
    """对对话中所有文本字段进行关键词替换。"""
    for turn in conversations:
        for field in _TEXT_FIELDS:
            if field in turn and isinstance(turn[field], str):
                for old, new in NAME_REPLACEMENTS:
                    turn[field] = turn[field].replace(old, new)
    return conversations


def extract_tools(conversations):
    """
    从对话中提取 tools 参数（与 SFTDataset.create_chat_prompt 逻辑一致）。
    如果第一条非 system 对话有 function 字段，提取为 tools。
    """
    for i, turn in enumerate(conversations):
        if turn.get("role") != "system":
            if turn.get("function"):
                return turn["function"]
            break
    return None


def pre_processing_chat(conversations, add_system_ratio=0.2):
    """概率性添加 system prompt。带有 tools 的对话不处理。"""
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
    # 工具调用对话不添加 system prompt
    if any(conv.get('tools') for conv in conversations):
        return conversations
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations


def post_processing_chat(prompt_content, empty_think_ratio=0.2):
    """以 80% 概率移除空 <think> 标签"""
    if '<think>\n\n</think>\n\n' in prompt_content and random.random() > empty_think_ratio:
        prompt_content = prompt_content.replace('<think>\n\n</think>\n\n', '')
    return prompt_content


def _clean_turn(turn):
    """
    清洗对话中的每一轮，保留全部训练信号。
    核心策略：
    - role / function / name / tool_calls：直接保留
    - reasoning_content（DeepSeek 思考链）：合并到 content 中，不丢弃
    - 其他未知字段：丢弃

    MiniMind 的 ChatML 模板不识别 reasoning_content，
    但 CoT 思考链有训练价值，拼入 content 后模板能正常渲染。
    """
    # 合并 reasoning_content → content
    content = turn.get("content") or ""
    reasoning = turn.get("reasoning_content")
    if reasoning:
        content = f"{reasoning}\n\n{content}"

    result = {"role": turn["role"], "content": content}
    # 工具调用相关字段直接保留
    for key in ("function", "name", "tool_calls"):
        if key in turn:
            result[key] = turn[key]
    return result


def _render_safely(tokenizer, messages, tools, fallback_conversation):
    """
    安全渲染 apply_chat_template。
    主尝试：保留原始结构（含 function/tool_calls）+ 传 tools 参数
    若失败则降级：清理为 pure dialogue（只保留 role/content，不传 tools）
    """
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, tools=tools
        )
    except Exception:
        # 降级：只留 role/content，不传 tools
        safe_msgs = [
            {"role": turn["role"], "content": turn.get("content") or ""}
            for turn in fallback_conversation
        ]
        return tokenizer.apply_chat_template(
            safe_msgs, tokenize=False, add_generation_prompt=False
        )


def generate_labels(input_ids, assistant_prefix, eos_id):
    """仅监督 assistant 的回答和真实 EOS，输入尚未 padding。"""
    if not assistant_prefix or eos_id is None:
        raise ValueError("SFT requires an assistant prefix and EOS token")

    labels = [-100] * len(input_ids)
    i = 0
    while i < len(input_ids):
        if input_ids[i:i + len(assistant_prefix)] != assistant_prefix:
            i += 1
            continue
        i += len(assistant_prefix)
        while i < len(input_ids):
            token = input_ids[i]
            labels[i] = token
            i += 1
            if token == eos_id:
                break
    return labels


def process(jsonl_path, tokenizer, max_length, output_dir, num_samples=None):
    from datasets import load_dataset
    from tqdm import tqdm

    os.makedirs(output_dir, exist_ok=True)

    # 加载数据
    dataset = load_dataset("json", data_files=jsonl_path, split="train")
    if num_samples:
        dataset = dataset.select(range(num_samples))

    _write_dataset(tqdm(dataset, desc="Tokenizing SFT data"), tokenizer, max_length, output_dir)


def _write_dataset(dataset, tokenizer, max_length, output_dir):
    if max_length < 2:
        raise ValueError("SFT max_length must be at least 2 for next-token prediction")
    if not tokenizer.bos_token or tokenizer.eos_token_id is None:
        raise ValueError("SFT ChatML requires BOS and EOS tokens")
    assistant_prefix = tokenizer(
        f"{tokenizer.bos_token}assistant\n", add_special_tokens=False
    ).input_ids
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    total = len(dataset)
    kept = 0
    tool_call_count = 0

    input_ids_arr = np.full((total, max_length), pad_id, dtype=np.int32)
    labels_arr    = np.full((total, max_length), -100, dtype=np.int32)

    # 逐条处理
    for sample in dataset:
        if not sample.get("conversations"):
            continue
        # 关键词过滤：替换模型名称/作者等（与 MiniMind 解耦）
        sample["conversations"] = apply_name_filter(sample["conversations"])
        conversation = pre_processing_chat(sample["conversations"])

        # 清洗每一轮：去掉 reasoning_content 等模板不认识的字段
        conversation = [_clean_turn(turn) for turn in conversation]

        # ---- 提取 tools 参数 ----
        tools = extract_tools(conversation)

        if tools:
            # 工具调用数据：保留原始结构，传 tools 参数让 template 渲染
            messages = conversation
            prompt = _render_safely(
                tokenizer, messages, tools=tools,
                fallback_conversation=conversation
            )
        else:
            # 纯对话：只保留 role/content，安全保险
            messages = [
                {"role": turn["role"], "content": turn.get("content") or ""}
                for turn in conversation
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )

        prompt = post_processing_chat(prompt)

        tokens = tokenizer(prompt, add_special_tokens=False).input_ids[:max_length]
        labels = generate_labels(tokens, assistant_prefix, tokenizer.eos_token_id)
        # 训练时 logits[:, :-1] 对应 labels[:, 1:]，第 0 位不参与损失。
        if not any(label != -100 for label in labels[1:]):
            continue
        input_ids_arr[kept, :len(tokens)] = tokens
        labels_arr[kept, :len(tokens)] = labels
        kept += 1
        if tools:
            tool_call_count += 1

    if kept == 0:
        raise ValueError("No supervised SFT tokens. Check max_length and the assistant chat template.")
    input_ids_arr = input_ids_arr[:kept]
    labels_arr = labels_arr[:kept]

    # 保存
    input_path = os.path.join(output_dir, "sft_input_ids.npy")
    labels_path = os.path.join(output_dir, "sft_labels.npy")
    np.save(input_path, input_ids_arr)
    np.save(labels_path, labels_arr)

    print(f"预处理完成，共 {total} 条，保留 {kept} 条，跳过无有效监督标签的样本 {total - kept} 条")
    print(f"   input_ids: {input_path} → shape {input_ids_arr.shape}")
    print(f"   labels:    {labels_path} → shape {labels_arr.shape}")
    if tool_call_count > 0:
        print(f"    工具调用数据: {tool_call_count} 条（已保留 function 字段）")


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="./data/sft_t2t_mini.jsonl")
    parser.add_argument("--tokenizer_root", default="./model/minimind")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--output_dir", default="./data")
