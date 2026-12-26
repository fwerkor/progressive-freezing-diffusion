"""Select text-only Qwen4 weights from a full multimodal checkpoint."""


def text_weight_name(name: str):
    """Map full-checkpoint keys to Qwen4MoeForCausalLM keys, or drop vision."""
    if name.startswith('model.visual.'):
        return None
    if name.startswith('model.language_model.'):
        return 'model.' + name[len('model.language_model.'):]
    if name.startswith('model.mtp.'):
        return None
    return name
