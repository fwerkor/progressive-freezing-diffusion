"""Segmented linear plus packed QSA forward for the Qwen4 PFD prototype."""

import torch


def forward_two_layer(model, noisy, clean, config, position_ids=None):
    text = model.model
    prefix_hidden = text.embed_tokens(clean[:, :4])
    current_hidden = text.embed_tokens(noisy[:, 4:])
    clean_current = text.embed_tokens(clean[:, 4:])
    hidden = torch.cat((prefix_hidden, current_hidden, prefix_hidden, clean_current), dim=1)
    hidden = hidden.repeat(1, 1, config.hc_count)
    if position_ids is None:
        position_ids = torch.arange(hidden.shape[1], device=hidden.device)
    position_ids = position_ids.view(1, 1, -1).expand(4, hidden.shape[0], -1)[1:]
    position_embeddings = text.rotary_emb(hidden, position_ids)
    layer = text.layers[0]
    hidden, hyper_input, injection = layer.attn_hyper_connection(hidden)
    # Clean prefix recurrent state is computed independently from the noisy
    # current block. Its convolution context may be visible, but its SSM state
    # is the only initial recurrent state allowed into the current block.
    # current block. The noisy previous block is never supplied.
    from v1.qwen4_differentiable_delta import delta_with_state
    clean_out, state, clean_conv = delta_with_state(layer.linear_attn, hidden[:, :4])
    current_out, _, _ = delta_with_state(
        layer.linear_attn, hidden[:, 4:8], state, conv_prefix=clean_conv)
    clean_current_out, _, _ = delta_with_state(
        layer.linear_attn, hidden[:, 12:16], state, conv_prefix=clean_conv)
    hidden = torch.cat((clean_out, current_out, clean_out, clean_current_out), dim=1)
    hidden = hyper_input + (hidden.unsqueeze(-2) * injection.unsqueeze(-1)).flatten(-2)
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
