"""Chat interactively with a fine-tuned MiniSnail model."""

from minisnail.inference import load_model, parse_args, prompts
from minisnail.tokenizer import get_tokenizer
from minisnail.util import console


def main():
    args = parse_args("MiniSnail SFT chat", stage="sft")
    model = load_model(args)
    tokenizer = get_tokenizer(model.config)
    generation = model.config.generation
    context = args.context
    history = []
    if args.prompt is None:
        console.print("SFT 对话 · /clear 清空历史 · /context on 或 /context off 切换上下文")
        console.print("上下文已开启" if context else "上下文已关闭")

    for prompt in prompts(args.prompt):
        if args.prompt is None:
            command = prompt.strip()
            if command == "/clear":
                history = []
                console.print("历史已清空")
                continue
            if command in ("/context on", "/context off"):
                context = command == "/context on"
                if not context:
                    history = []
                console.print("上下文已开启" if context else "上下文已关闭，历史已清空")
                continue
        else:
            console.print("Prompt:")
            console.print(prompt, markup=False)

        response, messages = model.chat(
            prompt, tokenizer, history=history if context else None,
            max_tokens=generation.max_tokens,
            temperature=generation.temperature,
            top_k=generation.top_k,
            repetition_penalty=generation.repetition_penalty,
        )
        if context:
            history = messages
        console.print("Response:" if args.prompt is not None else "MiniSnail>")
        console.print(response, markup=False)


if __name__ == "__main__":
    main()
