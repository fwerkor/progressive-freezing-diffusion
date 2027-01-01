from types import SimpleNamespace

import pytest
import torch

from v1.fastdllm_pfd import generate_pfd_fastdllm


class TracedModel:
    def __init__(self):
        self.calls = []

    def __call__(self, *, input_ids, use_cache, update_past_key_values,
                 block_size=32, past_key_values=None, use_block_cache=False,
                 block_past_key_values=None, **kwargs):
        self.calls.append((input_ids.clone(), past_key_values, update_past_key_values))
        logits = torch.zeros((*input_ids.shape, 8))
        logits[..., 2] = 10
        cache = (past_key_values or 0) + input_ids.size(1)
        return SimpleNamespace(logits=logits, past_key_values=cache,
                               block_past_key_values=cache)


@pytest.mark.parametrize('prompt_length', [1, 3, 4, 5, 8])
@pytest.mark.parametrize('count', [0, 1, 6])
def test_exact_length_prompt_and_cache_alignment(prompt_length, count):
    model = TracedModel()
    prompt = torch.ones((1, prompt_length), dtype=torch.long)
    out, calls = generate_pfd_fastdllm(model, prompt, max_new_tokens=count,
                                       block_size=4, small_block_size=2, mask_id=7)
    assert torch.equal(out[:, :prompt_length], prompt)
    assert out[:, prompt_length:].tolist() == [[2] * count]
    assert calls == len(model.calls)
    if not count:
        assert not model.calls
        return
    cache = 0
    for tokens, incoming_cache, update in model.calls:
        assert (incoming_cache or 0) == cache
        if update:
            assert not (tokens == 7).any()
            cache += tokens.size(1)
        else:
            assert tokens.size(1) == 4
    assert cache == (prompt_length + count - 1) // 4 * 4


def test_native_seed_respects_length_budget_and_block_cap():
    model = TracedModel()
    prompt = torch.ones((1, 2), dtype=torch.long)
    out, _ = generate_pfd_fastdllm(
        model, prompt, max_new_tokens=3, max_blocks=1,
        block_size=4, small_block_size=2, mask_id=7, native_seed=True)
    assert out.shape[1] == 5
    out, _ = generate_pfd_fastdllm(
        model, prompt, max_new_tokens=8, max_blocks=1,
        block_size=4, small_block_size=2, mask_id=7, native_seed=True)
    assert out.shape[1] == 6
    out, stats = generate_pfd_fastdllm(
        model, prompt, max_new_tokens=0,
        block_size=4, small_block_size=2, mask_id=7, native_seed=True,
        return_stats=True)
    assert torch.equal(out, prompt)
    assert stats == 0


def test_subblock_eos_truncates_before_following_unresolved_tokens():
    class EosModel(TracedModel):
        def __call__(self, *, input_ids, **kwargs):
            result = super().__call__(input_ids=input_ids, **kwargs)
            result.logits[..., 2] = 0
            result.logits[..., 5] = 10
            return result
    model = EosModel()
    prompt = torch.ones((1, 2), dtype=torch.long)
    out, _ = generate_pfd_fastdllm(
        model, prompt, max_new_tokens=8, block_size=4, small_block_size=2,
        mask_id=7, stop_token=5, native_seed=True,
        subblock_freeze=True, prefix_subblock=True, use_block_cache=True)
    assert out[0, 2:].tolist() == [5]
    assert not (out == 7).any()
    out, _ = generate_pfd_fastdllm(
        EosModel(), prompt, max_new_tokens=6, block_size=4, small_block_size=2,
        mask_id=7, stop_token=None, native_seed=True,
        subblock_freeze=True, prefix_subblock=True, use_block_cache=True)
    assert out.shape[1] == prompt.shape[1] + 6


def test_subblock_eos_stops_without_entering_next_block():
    class EosModel(TracedModel):
        def __call__(self, *, input_ids, **kwargs):
            result = super().__call__(input_ids=input_ids, **kwargs)
            result.logits[..., 2] = 0
            result.logits[..., 5] = 10
            return result
    model = EosModel()
    prompt = torch.ones((1, 2), dtype=torch.long)
    out, _ = generate_pfd_fastdllm(
        model, prompt, max_new_tokens=8, block_size=4, small_block_size=2,
        mask_id=7, stop_token=5, native_seed=True)
    assert out[0, 2:].tolist() == [5]


def test_boundary_guard_defers_second_slot_and_does_not_seed_block():
    model = TracedModel()
    prompt = torch.ones((1, 4), dtype=torch.long)
    _, calls = generate_pfd_fastdllm(model, prompt, max_new_tokens=2,
                                     block_size=4, small_block_size=2, mask_id=7,
                                     guard_boundary=True)
    assert calls == 3
    assert model.calls[1][0].tolist() == [[7, 7, 7, 7]]
    assert model.calls[2][0].tolist() == [[2, 7, 7, 7]]


def test_conservative_and_multi_commit_parameter_routing():
    for kwargs in (dict(subblock_freeze=True), dict(multi_commit=True)):
        out, _ = generate_pfd_fastdllm(
            TracedModel(), torch.ones((1, 2), dtype=torch.long), max_new_tokens=4,
            block_size=4, small_block_size=2, mask_id=7, native_seed=True,
            use_block_cache=True, **kwargs)
        assert out.shape[1] == 6


def test_prefix_commit_advances_multiple_confident_tokens():
    class ConfidentModel(TracedModel):
        def __call__(self, **kwargs):
            result = super().__call__(**kwargs)
            result.logits[..., 2] = 20
            return result
    model = ConfidentModel()
    prompt = torch.ones((1, 2), dtype=torch.long)
    out, stats = generate_pfd_fastdllm(
        model, prompt, max_new_tokens=4, block_size=4, small_block_size=4,
        mask_id=7, prefix_commit=True, return_stats=True)
    assert out[0, 2:].tolist() == [2, 2, 2, 2]
    assert stats['calls'] == 3
    assert stats['advances'][0] == 2
