"""Continue a text prompt with a pretrained MiniSnail model."""

from minisnail.generate import generate_text
from minisnail.inference import load_model, parse_args, prompts
from minisnail.tokenizer import get_tokenizer


def main():
    '''
    args:
        --config      default="config.json"
        --model-path
        --prompt      optional, run once (example: 今天天气不错)
        --device
        --max-tokens
    '''
    args = parse_args("MiniSnail text completion", stage="lm")
    model = load_model(args)
    tokenizer = get_tokenizer(model.config)
    if args.prompt is None:
        print("预训练模型 · 每次输入独立续写")
    for prompt in prompts(args.prompt):
        generate_text(model, tokenizer, prompt, model.config)


if __name__ == "__main__":
    main()
