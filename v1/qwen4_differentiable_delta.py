"""Differentiable Qwen4 DeltaNet without inference-cache mutation."""

import torch
from torch.nn import functional as F

from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    causal_conv1d_forward,
    torch_chunk_gated_delta_rule,
)


def delta_with_state(layer, hidden_states, initial_state=None, conv_prefix=None,
                     attention_mask=None):
    """Return (output, new_state), keeping recurrent state in the autograd graph."""
    if attention_mask is not None:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
    batch_size, seq_len, _ = hidden_states.shape
    mixed_qkv = layer.in_proj_qkv(hidden_states).transpose(1, 2)
    raw_conv_input = mixed_qkv
    z = layer.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, layer.head_v_dim)
    b = layer.in_proj_b(hidden_states)
    a = layer.in_proj_a(hidden_states)
    if conv_prefix is not None:
        # Carry the clean convolution context without sharing the recurrent SSM
        # state. The prefix is a differentiable tensor, not an inference cache.
        mixed_qkv = torch.cat((conv_prefix, mixed_qkv), dim=2)
    mixed_qkv = causal_conv1d_forward(
        layer.conv1d, mixed_qkv, None, layer.layer_idx,
        activation=layer.activation,
    ).transpose(1, 2)
    if conv_prefix is not None:
        mixed_qkv = mixed_qkv[:, -seq_len:]
    query, key, value = torch.split(
        mixed_qkv, [layer.key_dim, layer.key_dim, layer.value_dim], dim=-1)
    query = query.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, layer.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, layer.head_v_dim)
    beta = b.sigmoid()
    g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)
    output, new_state = torch_chunk_gated_delta_rule(
        query, key, value, g=g, beta=beta,
        initial_state=initial_state, output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    output = layer.norm(output.reshape(-1, layer.head_v_dim), z.reshape(-1, layer.head_v_dim))
    output = layer.out_proj(output.reshape(batch_size, seq_len, -1))
    return output, new_state, raw_conv_input
