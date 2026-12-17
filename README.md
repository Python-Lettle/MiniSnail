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
