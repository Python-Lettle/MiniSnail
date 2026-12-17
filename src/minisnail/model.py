'''
Author: Lettle && 1071445082@qq.com
LastEditors: Lettle && 1071445082@qq.com
LastEditTime: 2026-12-17 15:55:26
Copyright: MIT License
Description: 
'''
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor
from einops import rearrange, einsum

from minisnail.config import SnailConfig
from minisnail.debug import console

def init_model(config: SnailConfig, device=None, dtype=None):
    '''Load a model using the options in config. \n
    It is optional to load the model from a certain weight file.
    '''
    model = SnailModel(config, device=device, dtype=dtype)
    return model

class PWFFN(nn.Module):
    '''
        PWFFN --- Position-Wise Feed-Forward Network
        A SiLU-based SwiGLU network
    '''
    def __init__(self, d_ff: int, d_model: int, device=None, dtype=None):
        super().__init__()
        self.W1: Float[Tensor, " d_ff d_model"] = nn.Parameter(
            torch.empty(d_ff, d_model, device=device, dtype=dtype), requires_grad=True)
        self.W2: Float[Tensor, " d_model d_ff"] = nn.Parameter(
            torch.empty(d_model, d_ff, device=device, dtype=dtype), requires_grad=True) 
        self.W3: Float[Tensor, " d_ff d_model"] = nn.Parameter(
            torch.empty(d_ff, d_model, device=device, dtype=dtype), requires_grad=True)

        # torch.empty 只分配内存不清零，必须显式初始化，否则从零训练时前向用的是未定义数值
        for weight in (self.W1, self.W2, self.W3):
            nn.init.normal_(weight, mean=0.0, std=0.02)

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        '''
            FFN(x) = SwiGLU(x, w1, w2, w3) = w2( SiLU(w1 * x) ⊙ (w3 * x) )
        '''
        w1x = einsum(self.W1, x, "... d_ff d_model, ... d_model -> ... d_ff")    # Shape: [... d_ff]
        w3x = einsum(self.W3, x, "... d_ff d_model, ... d_model -> ... d_ff")    # Shape: [... d_ff]
        silu_result = F.silu(w1x)                         # SiLU(w1 * x)  Shape: [... d_ff]
        FFNx = einsum(self.W2, silu_result.mul(w3x), "... d_model d_ff, ... d_ff -> ... d_model")

        return FFNx
        
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None, dtype=None):
        '''
            Build RoPE module
            theta: float,       RoPE's theta value
            d_k: int,           query and key dimension
            max_seq_len: int,   Input sequence length
            device: torch.device | None = None Device to store the buffer on
            dtype: torch.dtype | None = None Data type for the angle cache
        '''
        super().__init__()

        angle_cache = RotaryPositionalEmbedding.init_cache(max_seq_len, d_k, theta)
        if device is not None or dtype is not None:
            angle_cache = angle_cache.to(device=device, dtype=dtype)
        self.register_buffer(
            "angle_cache",
            angle_cache, persistent=False
        )

    @staticmethod
    def init_cache(max_seq_len: int, d_k: int, theta: float) -> tuple[Float[torch.Tensor, "half_dim"], Float[torch.Tensor, "half_dim"]]:
        '''
            Initialize RoPE buffer
            max_seq_len: int,   Input sequence length
            d_k: int,           query and key dimension
            theta: float,       RoPE's theta value
            device: torch.device | None = None Device to store the buffer on
        '''
        # 计算 theta 值的幂次
        # theta_pow: (d_k,)
        theta_pow = theta ** (-torch.arange(0, d_k, 2) / d_k)

        # 生成 i_range: (max_seq_len, 1)
        i_range = torch.arange(max_seq_len).unsqueeze(-1)

        # 计算 freqs: (max_seq_len, d_k)
        freqs = torch.mul(theta_pow, i_range)       # freqs = theta^( -(2k-2) / d_k)

        cos, sin = torch.cos(freqs), torch.sin(freqs)
        return torch.stack((cos, sin))

    def forward(self, x: Float[Tensor, " ... seq_len d_k"]) -> torch.Tensor:
        '''
            Apply RoPE to input tensor x
            x: Float[Tensor, " ... seq_len d_k"] Input tensor
            Returns:
                Float[Tensor, " ... seq_len d_k"] Rotated tensor
        '''
        seq_len = x.shape[-2]
        # Dynamically generate position indices
        token_positions = torch.arange(seq_len, device=x.device)

        # Slice input tensor by odd-even positions
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        # Get corresponding cos sin values according to token positions
        cos, sin = self.angle_cache[:, token_positions, :]

        # Apply rotation to each x pair
        x1_rot = cos * x1 - sin * x2
        x2_rot = sin * x1 + cos * x2
        result = torch.stack((x1_rot, x2_rot), dim=-1).flatten(-2)
        # FP32 trigonometric buffers promote the rotation under autocast.
        # SDPA requires the rotated Q/K and projected V to share a dtype.
        return result.to(dtype=x.dtype)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, rope_embedding=None, device=None, dtype=None):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads

        self.d_k: int = d_model // num_heads
        self.d_v: int = self.d_k

        # Construct multi-head Q K V matrices
        self.W_Q = nn.Linear(d_model, d_model, device=device, dtype=dtype)
        self.W_K = nn.Linear(d_model, d_model, device=device, dtype=dtype)
        self.W_V = nn.Linear(d_model, d_model, device=device, dtype=dtype)
        self.W_O = nn.Linear(d_model, d_model, device=device, dtype=dtype)

        self.rope_embedding = rope_embedding

    def forward(self, X: Float[Tensor, " ... sequence_length d_in"]) -> Float[Tensor, " ... sequence_length d_out"]:
        # 1. Linear projection to get Q K V (all heads together)
        Q = self.W_Q(X)
        K = self.W_K(X)
        V = self.W_V(X)

        # 2. Transform to multi-head form (batch_size, seq_len, d_model) -> (batch_size, seq_len, num_heads, d_k)
        Q = rearrange(Q, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        K = rearrange(K, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        V = rearrange(V, "... seq_len (num_heads d_v) -> ... num_heads seq_len d_v", num_heads=self.num_heads)
        
        # 2.5 Apply RoPE to Q K (if provided)
        if self.rope_embedding:
            Q = self.rope_embedding(Q)
            K = self.rope_embedding(K)

        # 3. Use causal encoding to calculate scaled dot-product attention
        multi_head_output: Float[Tensor, " ... queries d_v"] = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        multi_head_output = rearrange(multi_head_output, "... num_heads seq_len d_v -> ... seq_len (num_heads d_v)")

        output = self.W_O(multi_head_output)

        return output

class SnailBlock(nn.Module):
    def __init__(self, config: SnailConfig, rope_embedding=None, device=None, dtype=None) -> None:
        super().__init__()
        self.config = config
        d_model: int = config.model.d_model
        num_heads: int = config.model.num_heads
        d_ff: int = config.model.d_ff
        
        self.multihead_attention = MultiHeadSelfAttention(d_model, num_heads, rope_embedding=rope_embedding, device=device, dtype=dtype)
        self.ffn = PWFFN(d_ff, d_model, device=device, dtype=dtype)
        self.norm1 = nn.RMSNorm(d_model, eps=config.model.rms_norm_eps, device=device, dtype=dtype)
        self.norm2 = nn.RMSNorm(d_model, eps=config.model.rms_norm_eps, device=device, dtype=dtype)
        
    def forward(self, X: Float[Tensor, "... seq_len d_model"]) -> Float[Tensor, "... seq_len d_model"]:
        # 1. Pre-norm
        _X = self.norm1(X)
        # 2. Causal Multi-Head Self-Attention
        _X = self.multihead_attention(_X)
        # 3. X1 = X + multi_head_output
        X1 = X + _X
        # 4. Pre-norm
        __X = self.norm2(X1)
        # 5. Position-Wise Feed-Forward
        __X = self.ffn(__X)
        # 6. Output = X1 + PWFFN(X1)
        output = X1 + __X
        return output

class SnailModel(nn.Module):
    def __init__(
        self,
        config: SnailConfig,
        device: torch.device = None,
        dtype: torch.dtype = None,
    ) -> None:
        '''Constructor for SnailModel'''
        super().__init__()
        self.config = config
        self.device = device
        self.dtype = dtype

        # 1. Token Embedding 
        self.embedding = nn.Embedding(config.model.vocab_size, config.model.d_model, device=device, dtype=dtype)

        # 2. Rotary Positional Embedding Layer for Transformer Blocks
        self.d_k = config.model.d_model // config.model.num_heads
        self.rope = RotaryPositionalEmbedding(config.model.rope_theta, self.d_k, config.model.context_length, device=device, dtype=dtype)

        # 3. SnailModel Blocks
        self.blocks = nn.ModuleList([SnailBlock(config, rope_embedding=self.rope, device=device, dtype=dtype) for _ in range(config.model.num_layers)])

        # 4. Final Norm
        self.norm = nn.RMSNorm(config.model.d_model, eps=config.model.rms_norm_eps, device=device, dtype=dtype)
        
        # 5. Output Linear Layer
        self.output = nn.Linear(config.model.d_model, config.model.vocab_size, device=device, dtype=dtype)

    def forward(self, X: Float[Tensor, "... seq_len"]) -> Float[Tensor, "... seq_len vocab_size"]:
        # 1. Token Embedding
        X = self.embedding(X)
        # 2. Transformer Blocks
        for block in self.blocks:
            X = block(X)
        # 3. Final Norm
        X = self.norm(X)
        # 4. Output Embedding
        output = self.output(X)
        return output

    @staticmethod
    def _apply_repetition_penalty(logits: torch.Tensor, token_ids, penalty: float) -> torch.Tensor:
        '''
            Apply repetition penalty to the last-step logits.
            For a repeated token, a positive logit is divided and a negative logit is multiplied by
            the penalty, so that both signs become less likely to be sampled again.
        '''
        logits = logits.clone()
        for token_id in token_ids:
            value = logits[:, token_id]
            logits[:, token_id] = torch.where(value > 0, value / penalty, value * penalty)
        return logits

    @torch.no_grad()
    def generate(self, X: torch.Tensor,
                max_tokens=8192,
                temperature=0.85,
                repetition_penalty=1.2,
                top_k=50,
                eos_token_id=2,
                do_sample=True,
                skip_prompt=True,
                ):
        if X.dim() == 1:
            X = X.unsqueeze(0)
        X = X.long()
        # 仅对前向输入滑窗，返回序列独立保留完整的提示词和生成内容。
        context_length = self.config.model.context_length
        context = X[:, -context_length:]
        output = [] if skip_prompt else [X]

        for _ in range(max_tokens):
            logits = self.forward(context)
            next_token_logits = logits[:, -1] / temperature

            if do_sample:
                # 在 temperature 缩放之后、top-k 之前加
                if repetition_penalty > 1.0:
                    next_token_logits = self._apply_repetition_penalty(
                        next_token_logits, context[0].tolist(), repetition_penalty
                    )
                if top_k:
                    topk_values, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                    threshold = topk_values[:, -1].unsqueeze(-1)
                    next_token_logits = next_token_logits.masked_fill(
                        next_token_logits < threshold, float("-inf")
                    )

                probs = F.softmax(next_token_logits, dim=-1)
                next_token_id = torch.multinomial(probs, 1)
            else:
                next_token_id = next_token_logits.argmax(dim=-1, keepdim=True)

            # 遇到 EOS 停止
            if eos_token_id is not None and next_token_id.item() == eos_token_id:
                break

            output.append(next_token_id)
            context = torch.cat((context, next_token_id), dim=-1)[:, -context_length:]

        return torch.cat(output, dim=-1) if output else X[:, :0]


    def chat(self, message, tokenizer, history=None, **kwargs):
        '''
            Single- or multi-turn chat.
            The given history is never modified. Returns (response, messages), where messages is a
            new list holding the whole conversation including this turn, ready to be passed back as
            history for the next turn.
        '''
        messages = list(history or [])
        messages.append({"role": "user", "content": message})

        # 手动构造 prompt：用模板渲染对话，但不加 generation_prompt
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        # 只加 assistant 标记，不加 <think> 标签
        prompt += "<|im_start|>assistant\n"

        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(
            self.config.system.device
        )

        output_ids = self.generate(
            input_ids,
            eos_token_id=tokenizer.eos_token_id,
            **kwargs
        )

        response = tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True,
        )
        messages.append({"role": "assistant", "content": response})
        return response, messages
