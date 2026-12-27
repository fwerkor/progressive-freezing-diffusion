"""Exact per-layer hidden/output reuse prototype for frozen PFD positions."""

import torch

from v1.sparse_attention import sparse_attention_forward


@torch.no_grad()
def decoder_layer_with_reuse(layer, hidden_states, position_embeddings,
                             query_mask, committed_attention=None,
                             committed_output=None, **kwargs):
    """Return a layer output while reusing committed attention/final outputs.

    ``committed_attention`` is the output after self-attention and before the
    residual/MLP. ``committed_output`` is the final decoder-layer output. Both
    are required for exact reuse; caching only K/V is insufficient.
    """
    if committed_attention is None or committed_output is None or query_mask.all():
        result = layer(hidden_states, position_embeddings=position_embeddings,
                       **kwargs)
        # The caller must collect these intermediates with the same layer
        # equations when establishing a committed snapshot.
        return result, None, None
    residual = hidden_states
    normed = layer.input_layernorm(hidden_states)
    attention_kwargs = {
        key: kwargs[key] for key in (
            'past_key_value', 'block_past_key_values', 'replace_position'
        ) if key in kwargs
    }
    attention = sparse_attention_forward(
        layer.self_attn, normed, position_embeddings,
        query_mask=query_mask, committed_output=committed_attention,
        **attention_kwargs,
    )
    after_attention = residual + attention
    # Reuse the final output at committed positions, and only run MLP on new
    # positions. This is exact only when the attention output cache is also
    # isolated from tentative updates.
    after_norm = layer.post_attention_layernorm(after_attention)
    mlp = layer.mlp(after_norm)
    candidate = after_attention + mlp
    output = committed_output.clone()
    output[:, query_mask[0]] = candidate[:, query_mask[0]]
    return output, attention, candidate
