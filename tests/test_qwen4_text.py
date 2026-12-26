from v1.qwen4_text import text_weight_name


def test_qwen4_text_weight_mapping():
    assert text_weight_name('model.language_model.layers.0.linear_attn.weight') == 'model.layers.0.linear_attn.weight'
    assert text_weight_name('lm_head.weight') == 'lm_head.weight'
    assert text_weight_name('model.visual.proj.weight') is None
    assert text_weight_name('model.mtp.layers.0.weight') is None
