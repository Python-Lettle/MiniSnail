# MiniSnail
Lettle's small language model is designed to simulate all the capabilities of a large model with a much smaller parameter model.

## 运行模型

在项目根目录使用 Python 3.10 或更高版本。已有训练环境可直接运行下面的推理命令。新环境可先安装推理依赖和本地包。

```bash
python -m pip install "torch>=2.4" "transformers>=4.46,<5" "einops>=0.6" jaxtyping numpy rich
python -m pip install -e .
```

将训练时使用的配置保存为 `config.json`，或通过 `--config` 指定路径。没有配置文件时使用 `SnailConfig` 的默认值。模型结构和分词器需与权重匹配。

```bash
# 预训练模型续写
python runs/run_lm.py --model-path ./output/model_best.pt --prompt "春天到了，"

# SFT 模型单轮对话
python runs/run_sft.py --model-path ./output/sft_best.pt --prompt "推荐一部有趣的电影。"
```

两个入口都能读取训练检查点和单独保存的模型权重。省略 `--model-path` 时读取 `data.save_model_dir` 下的 `checkpoint.pt`，默认路径为 `./output/checkpoint.pt`。两个训练脚本使用相同的检查点文件名，切换模型时请核对路径。

默认使用 `system.device` 和 `generation` 中的采样参数。可以用 `--device cpu` 切换到 CPU，用 `--max-tokens 128` 限制新生成的 token 数。运行 `python runs/run_lm.py --help` 或 `python runs/run_sft.py --help` 查看完整参数。

## 准备训练数据

在项目根目录安装上面的依赖和本地包后运行。若旧数据由早期脚本生成，建议从原始 JSONL 重新处理。旧标签中漏掉的回答无法在加载时还原。保留旧实验时请使用独立输出目录，重新生成数据后请勿沿用旧的断点继续训练。

### 预训练

每行一个 JSON 字符串，或者带有 `text`、`content`、`s` 任一文本字段的对象。也支持成对的 `prompt` 和 `answer`，两者以换行分隔。

```bash
python scripts/data_tokenize.py --data_path ./data/pretrain_t2t_mini.jsonl \
    --train_ratio 0.8 --num_workers 2
```

脚本按原顺序保留非空文本的第一次出现，跳过坏行，按有效 JSON 行去除首尾空白后的字节数切分，至少保留一篇验证文档。文档不会被拆开，实际 token 比例可能与目标略有差异。每次运行都会重新生成训练集和验证集。可用 `--train_output_path` 和 `--valid_output_path` 指定路径。

默认产物 `data/train_dataset.npy` 和 `data/valid_dataset.npy` 沿用原有的裸 int32 格式，用 `np.fromfile(path, dtype=np.int32)` 读取。训练集至少需要一个完整批次，验证集至少需要 `context_length + 1` 个 token。

### SFT

每行一个含 `conversations` 的 JSON 对象，例如

```json
{"conversations":[{"role":"user","content":"你好"},{"role":"assistant","content":"你好，有什么可以帮你的？"}]}
```

```bash
python scripts/preprocess_sft.py --data_path ./data/sft_t2t_mini.jsonl \
    --output_dir ./data --max_length 512 --seed 42
```

脚本按 ChatML 模板处理多轮对话、`reasoning_content` 和 `tool_calls`，仅监督助手输出及其真实结束标记。用户、系统、工具结果和补齐位置的标签为 `-100`。含 ChatML 起止或填充标记的输入、重复会话、无有效监督的样本会被跳过并计数。默认保留原文，显式传入 `--replace_names` 才在系统和助手正文中替换项目及作者名称。

可用 `--num_samples 100` 试处理前 100 个非空行。产物 `sft_input_ids.npy` 和 `sft_labels.npy` 是标准 NumPy 数组。训练至少需要两条有效样本，`--max_length` 不能超过模型的 `context_length`。运行 SFT 训练前请在配置中指定预训练权重 `training.from_weight` 或 SFT 续训检查点。

两种预处理都会先写入临时文件。若替换成对文件时中断，训练会检测到 `.incomplete` 标记。请用同一组输出路径重新执行预处理，并在完成后启动训练。
