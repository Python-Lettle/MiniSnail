'''
Author: Lettle && 1071445082@qq.com
LastEditors: Lettle && 1071445082@qq.com
LastEditTime: 2026-12-17 15:55:37
Copyright: MIT License
Description: 
'''
import torch
import torch.nn.functional as F
import math
from einops import einsum
from torch import Tensor
from jaxtyping import Float, Bool
from collections.abc import Iterable

def silu(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)

def softmax(x: Tensor, dim=-1) -> Tensor:
    rescaled_input = x - torch.max(x, dim=dim, keepdim=True)[0]
    exponentiated_rescaled_input = torch.exp(rescaled_input)
    return exponentiated_rescaled_input / torch.sum(exponentiated_rescaled_input, dim=dim, keepdim=True)

def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... keys d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    d_k = Q.shape[-1]
    
    # 1. Calculate the dot product and scale
    similarity = einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys")
    scores = similarity / math.sqrt(d_k)

    # 2. Apply the Mask
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    attention_weights = softmax(scores, dim=-1)

    result = einsum(attention_weights, V, "... queries keys, ... keys d_v -> ... queries d_v")

    return result

def cross_entropy_loss(logits: Tensor, targets: Tensor, *, reduction="mean") -> Tensor:
    """Cross entropy for aligned [..., vocab] logits and [...] targets."""
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        targets.reshape(-1),
        ignore_index=-100,
        reduction=reduction,
    )


def cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    '''
    Cosine learning rate schedule with warmup.

    Args:
        it (int): Iteration number to get learning rate for.
        max_learning_rate (float): alpha_max, the maximum learning rate for
            cosine learning rate schedule (with warmup).
        min_learning_rate (float): alpha_min, the minimum / final learning rate for
            the cosine learning rate schedule (with warmup).
        warmup_iters (int): T_w, the number of iterations to linearly warm-up
            the learning rate.
        cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

    Returns:
        Learning rate at the given iteration under the specified schedule.
    '''
    if it < warmup_iters:
        # Warm up
        return it / warmup_iters * max_learning_rate
    elif it <= cosine_cycle_iters:
        # Cosine annealing
        return min_learning_rate + (max_learning_rate - min_learning_rate) * (1 + math.cos((it - warmup_iters) / (cosine_cycle_iters - warmup_iters) * math.pi)) / 2
    else:
        # Post annealing
        return min_learning_rate


def gradient_clipping(
    parameters: Iterable[torch.nn.Parameter],
    max_l2_norm: float,
    *,
    error_if_nonfinite: bool = True,
):
    return torch.nn.utils.clip_grad_norm_(
        parameters,
        max_norm=max_l2_norm,
        norm_type=2.0,
        error_if_nonfinite=error_if_nonfinite,
    )


def optimizer_step(model, optimizer, scaler, lr, max_norm, *, correction=1.0):
    """Finish one accumulation group, including a short final group."""
    if correction != 1.0:
        # Account for losses divided by the full group size. Do this before
        # unscale_ so GradScaler also checks the corrected gradients for overflow.
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(correction)

    scaler.unscale_(optimizer)
    # FP16 overflow is handled by GradScaler skipping this step and backing off.
    gradient_clipping(model.parameters(), max_norm, error_if_nonfinite=not scaler.is_enabled())
    for group in optimizer.param_groups:
        group["lr"] = lr
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
