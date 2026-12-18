# MiniSnail
Lettle's small language model is designed to simulate all the capabilities of a large model with a much smaller parameter model.

## Conda 测试环境

在项目根目录激活已有环境并运行测试。

```bash
conda activate minisnail
python -m pytest -q
```

仅在需要新建环境时执行以下命令。依赖版本在 Apple Silicon Mac 上验证，本地包使用可编辑安装。

```bash
CONDA_SUBDIR=osx-arm64 conda create -n minisnail python=3.13 pip
conda activate minisnail
conda config --env --set subdir osx-arm64
python -m pip install --index-url https://pypi.org/simple -r requirements-test.txt
```

## 使用 SwanLab 记录训练

预训练和 SFT 默认使用 SwanLab 在线模式。安装 `requirements-test.txt` 后，首次使用在线模式时在终端运行 `swanlab login`，也可以通过环境变量 `SWANLAB_API_KEY` 提供凭据。请勿把密钥写进训练配置，在线模式会上传配置及训练日志。

在训练配置 JSON 的顶层加入以下 `swanlab` 字段。省略时使用默认项目 `MiniSnail` 和当前登录账号的工作空间。

```json
{
  "swanlab": {
    "project": "MiniSnail",
    "workspace": null,
    "experiment_name": null,
    "mode": "online",
    "logdir": null
  }
}
```

准备好数据和各自的训练配置后，在项目根目录运行对应命令。两个入口都接受 `--config` 和 `--config_path`。

```bash
python scripts/train_lm.py --config config.json
python scripts/train_sft.py --config sft_config.json
```

实验通过 `job_type` 区分 `lm` 和 `sft`，按全局训练步数记录 `train/loss`、`train/lr` 和 `valid/loss`。环境变量 `SWANLAB_MODE` 优先于配置文件。使用 `offline` 时只在本地保存日志，默认目录为 `./swanlog/`。使用 `disabled` 时跳过 SDK 初始化和日志记录。

```bash
SWANLAB_MODE=offline python scripts/train_lm.py --config config.json
SWANLAB_MODE=disabled python scripts/train_sft.py --config sft_config.json
```

续训时设置 `training.use_checkpoint` 为 `true`，并通过 `training.from_checkpoint` 指定同一训练阶段的检查点。新检查点会保存 `swanlab_id`，在同一工作空间和项目中用该 ID 恢复实验。离线重启会生成新的日志目录。旧配置只沿用 `wandb.project`，显式提供的 `swanlab` 配置优先。原本可恢复的 W&B 检查点仍能恢复训练进度，首次切换时会创建新的 SwanLab 实验。

## 定期保存和恢复训练

在配置文件的 `training` 中设置 `checkpoint_interval`，默认每 1000 个微批次保存一次，设为 0 可关闭定期保存。计数跨 epoch 累加，与日志的 global_step 一致。若同一步需要验证，先验证再保存。即使梯度累积尚未完成，也会保存待更新的梯度。

定期检查点保存在 `data.save_model_dir` 下。预训练使用 `lm_checkpoint.pt`，SFT 使用 `sft_checkpoint.pt`。每个阶段只保留最新一份，先写临时文件再原子替换。不同实验建议使用独立目录。原有的中断保存仍使用 `checkpoint.pt`。

例如，从预训练定期检查点续训时，在原配置的 `training` 中更新以下字段，其余参数保持不变。

```json
{
  "training": {
    "checkpoint_interval": 1000,
    "use_checkpoint": true,
    "from_checkpoint": "./output/lm_checkpoint.pt"
  }
}
```

重新运行对应的训练脚本即可。若训练总步数不足保存间隔，不会生成定期检查点。正常完成后推理请使用最终权重或最佳权重。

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

省略 `--prompt` 进入交互模式，模型只加载一次。提供 `--prompt` 时仍只生成一次并退出。

```bash
python runs/run_sft.py                # 默认携带上下文
python runs/run_sft.py --no-context   # 每轮独立
python runs/run_lm.py                 # 每次独立续写
```

两个入口均可输入 `/exit` 或 `/quit` 退出。SFT 支持 `/clear` 清空历史、`/context off` 关闭上下文并清空历史、`/context on` 重新开启。历史仅在当前进程中保留，生成时只使用最近的 `context_length` 个 token。

未指定 `--model-path` 时，从 `data.save_model_dir`（默认 `./output/`）依次查找以下文件。

- SFT 使用 `sft_best.pt` → `sft_new.pt` → `checkpoint.pt`。
- 预训练使用 `model_best.pt` → `model_new.pt` → `checkpoint.pt`。

若检查点声明的阶段不匹配，脚本会拒绝加载。未指定设备且配置的 CUDA 不可用时自动使用 CPU。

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
