"""Mask-only query attention for native Fast-dLLM sub-block revisions."""

import torch

from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb


def sparse_attention_forward(attention, hidden_states, position_embeddings,
                             past_key_value=None, block_past_key_values=None,
                             replace_position=0, query_mask=None,
                             committed_output=None):
    """Compute attention only for unresolved queries, reusing committed KV.

    This is a numerical prototype for a single Fast-dLLM attention layer. It
    does not change model weights or the denoising policy.
    """
    if query_mask is None:
        query_mask = torch.ones(hidden_states.shape[:2], dtype=torch.bool,
                                device=hidden_states.device)
    shape = (*hidden_states.shape[:-1], -1, attention.head_dim)
    query = attention.q_proj(hidden_states).view(shape).transpose(1, 2)
    key = attention.k_proj(hidden_states).view(shape).transpose(1, 2)
    value = attention.v_proj(hidden_states).view(shape).transpose(1, 2)
    cos, sin = position_embeddings
    query, key = apply_rotary_pos_emb(query, key, cos, sin)
    if block_past_key_values is not None:
        if len(block_past_key_values) <= attention.layer_idx:
            raise ValueError('sparse prototype requires initialized block cache')
        cache_key = block_past_key_values[attention.layer_idx][0]
        cache_value = block_past_key_values[attention.layer_idx][1]
        cache_key[:, :, replace_position:replace_position + key.shape[2]] = key
        cache_value[:, :, replace_position:replace_position + value.shape[2]] = value
        key, value = cache_key, cache_value
    if past_key_value is not None and len(past_key_value) > attention.layer_idx:
        key = torch.cat((past_key_value[attention.layer_idx][0], key), dim=-2)
        value = torch.cat((past_key_value[attention.layer_idx][1], value), dim=-2)
    if attention.num_key_value_groups != 1:
        key = key.repeat_interleave(attention.num_key_value_groups, dim=1)
        value = value.repeat_interleave(attention.num_key_value_groups, dim=1)
    # Only unresolved queries are evaluated. The KV context remains complete.
    query = query[:, :, query_mask[0]]
    output = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, is_causal=False,
        scale=attention.scaling,
    )
    output = output.transpose(1, 2).contiguous()
    output = attention.o_proj(output.reshape(hidden_states.shape[0], output.shape[1], -1))
    if committed_output is not None:
        full = committed_output.clone()
        full[:, query_mask[0]] = output.reshape(1, int(query_mask.sum()), -1)
        return full
    return output
