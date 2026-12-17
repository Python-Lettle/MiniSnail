"""Continue a text prompt with a pretrained MiniSnail model."""

from minisnail.generate import generate_text
from minisnail.inference import load_model, parse_args
from minisnail.tokenizer import get_tokenizer


def main():
    args = parse_args("MiniSnail text completion", "我开发了一款小型语言模型，但是它的重复率太高")
    model = load_model(args)
    tokenizer = get_tokenizer(model.config)
    generate_text(model, tokenizer, args.prompt, model.config)


if __name__ == "__main__":
    main()
