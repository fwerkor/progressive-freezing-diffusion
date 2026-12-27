"""Correct segmented execution for the two-layer Qwen4 PFD prototype."""

import torch
from transformers.cache_utils import DynamicCache

from v1.qwen4_segmented import SegmentedLinear


def forward_two_layer(model, noisy, clean, config, position_ids=None):
    """Experimental segmented path; not yet a valid complete model forward."""
    raise NotImplementedError(
        'the complete Qwen4 segmented PFD forward is still under construction'
    )
    ids = torch.cat((noisy, clean), dim=1)
    text = model.model
    embeddings = text.embed_tokens(ids)
    hidden = embeddings.repeat(1, 1, config.hc_count)
    if position_ids is None:
        position_ids = torch.arange(ids.shape[1], device=ids.device)
    position_ids = position_ids.view(1, 1, -1).expand(4, ids.shape[0], -1)[1:]
    position_embeddings = text.rotary_emb(embeddings, position_ids)
    layer = text.layers[0]
    hidden, hyper_input, injection = layer.attn_hyper_connection(hidden)
    # The only recurrent state for the current noisy block comes from the
    # clean prefix. A noisy previous block is never fed to this layer.
    current = SegmentedLinear(layer.linear_attn, config)(
        hidden[:, :4], hidden[:, 4:])
    hidden = torch.cat((current, hidden[:, 4:]), dim=1)
    hidden = hyper_input + (current.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)
    hidden, hyper_input, injection = layer.mlp_hyper_connection(hidden)
    hidden = layer.mlp(hidden)
    hidden = hyper_input + (hidden.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)
    second = text.layers[1]
    hidden = second(
        hidden,
        position_embeddings=position_embeddings,
        attention_mask=None,
        cache=None,
    )
    hidden = text.hyper_connection_mixer(hidden)
    return model.lm_head(hidden)
