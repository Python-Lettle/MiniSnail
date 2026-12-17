"""Run a single chat turn with a fine-tuned MiniSnail model."""

from minisnail.inference import load_model, parse_args
from minisnail.tokenizer import get_tokenizer
from minisnail.util import console


def main():
    args = parse_args("MiniSnail SFT chat", "你最近有没有看过什么有趣的电影？")
    model = load_model(args)
    tokenizer = get_tokenizer(model.config)
    generation = model.config.generation
    response, _ = model.chat(
        args.prompt,
        tokenizer,
        max_tokens=generation.max_tokens,
        temperature=generation.temperature,
        top_k=generation.top_k,
        repetition_penalty=generation.repetition_penalty,
    )
    console.print("Prompt:")
    console.print(args.prompt, markup=False)
    console.print("Response:")
    console.print(response, markup=False)


if __name__ == "__main__":
    main()
