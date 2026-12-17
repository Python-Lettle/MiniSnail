'''
Author: Lettle && 1071445082@qq.com
Date: 2026-08-11 14:00:09
LastEditors: Lettle && 1071445082@qq.com
LastEditTime: 2026-12-17 15:47:11
Copyright: MIT License
Description: 
'''
import torch
import time
from transformers import PreTrainedTokenizer
from minisnail.model import SnailModel
from minisnail.config import SnailConfig
from minisnail.util import console

def generate_text(model: SnailModel, tokenizer: PreTrainedTokenizer, prompt: str, config: SnailConfig = None, device: torch.device = None):
    '''Generate text output by the model.
    '''
    device = torch.device(config.system.device) if device is None else device
    
    model.to(device)
    model.eval()

    prompt_ids: list[int] = tokenizer.encode(prompt)
    prompt_tensor: torch.Tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    start_time = time.time()
    with torch.no_grad():
        output_ids_tensor = model.generate(
            prompt_tensor,
            max_tokens=config.generation.max_tokens,
            temperature=config.generation.temperature,
            top_k=config.generation.top_k,
            eos_token_id=config.tokenizer.eos_token_id,
            repetition_penalty=config.generation.repetition_penalty,
        )

        console.print("Output token ids:")
        console.print(output_ids_tensor)

        output_ids: list[int] = output_ids_tensor[0].cpu().numpy().tolist()

        # ==== Merge the original prompt and the generated content ====
        full_ids = prompt_ids + output_ids
        text = tokenizer.decode(full_ids)
        console.print("Prompt:")
        console.print(prompt, markup=False)
        console.print("Generated Text:")
        console.print(text, markup=False)
    end_time = time.time()
    console.print(f"Generation time: {end_time - start_time:.2f} seconds")
