import json
from types import SimpleNamespace

import pytest
import torch

from v1.cache_isolation import cache_max_difference, clone_cache
from v1.subblock_prefix import denoise_subblock_prefix
from v1.train_subblock_trajectory import (
    evaluate, score_trajectory, trajectory_sample)


class TargetModel:
    """Return per-position target logits and record the decoder cache route."""

    def __init__(self):
        self.training = False
        self.device = torch.device('cpu')
        self.kwargs = None

    def eval(self):
        self.training = False

    def train(self, value):
        self.training = value

    def __call__(self, input_ids, **kwargs):
        self.kwargs = kwargs | dict(input_ids=input_ids)
        hidden = torch.full((*input_ids.shape, 8), -10.0, device=input_ids.device)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        target = (positions + 1).expand_as(input_ids).remainder(8)
        hidden.scatter_(-1, target.unsqueeze(-1), 10.0)
        return SimpleNamespace(logits=hidden)


def test_masked_only_loss_ignores_revealed_positions():
    # Full-block shifted logits at positions 0 and 1 target positions 0 and 1;
    # positions 1 and 2 target positions 1 and 2. Position 0 is not supervised.
    working = torch.tensor([[1, 7, 7]])
    state = dict(next_cached=False, past=None, start=0, end=2)
    loss, correct = score_trajectory(
        TargetModel(), (working, torch.tensor([0, 1]), state), 4, 7)
    assert loss.item() == pytest.approx(0.0)
    assert correct.tolist() == [True]


def test_cached_route_uses_recorded_cache_and_shifted_window_logits():
    model = TargetModel()
    from transformers.cache_utils import DynamicCache
    past, block_past = DynamicCache(), DynamicCache()
    working = torch.tensor([[1, 7, 7]])
    state = dict(next_cached=True, past=past, block_past=block_past, start=1, end=3)
    loss, correct = score_trajectory(
        model, (working, torch.tensor([1, 1]), state), 4, 7)
    assert loss.item() == pytest.approx(0.0)
    assert correct.tolist() == [True, True]
    assert model.kwargs['past_key_values'] is not past
    assert model.kwargs['block_past_key_values'] is not block_past
    assert model.kwargs['replace_position'] == 1
    assert model.kwargs['use_block_cache']
    assert model.kwargs['input_ids'].tolist() == [[7, 7]]


def test_full_block_route_matches_production_mask_and_cache_arguments():
    model = TargetModel()
    model.model = SimpleNamespace(eval_mask=lambda length, block, past: (
        torch.ones(length, length + past, dtype=torch.bool)))
    state = dict(next_cached=False, past=None, start=0, end=2)
    score_trajectory(model, (torch.tensor([[1, 7, 7]]), torch.tensor([0, 1]), state), 4, 7)
    assert model.kwargs['use_block_cache']
    assert model.kwargs['block_size'] == 4
    assert model.kwargs['attention_mask'].shape == (3, 3)
    assert model.kwargs['attention_mask'].device == model.device


def test_data_target_does_not_denoise_source_tokens(monkeypatch):
    row = {'ids': [11, 12, 13, 14], 'supervised': [True] * 4}
    args = SimpleNamespace(
        window=2, context=0, mask_id=9, teacher_threshold=.9,
        target_source='data', trajectory_steps=0)
    monkeypatch.setattr(
        'v1.train_subblock_trajectory.supervised_window',
        lambda *unused, **kwargs: dict(
        ids=torch.tensor([11, 12, 13, 14]), prefix=torch.tensor([[11]]),
        block=torch.tensor([[11, 9, 9, 9]]), block_start=0, context_start=0,
        start=1, end=3, prompt_length=1, active_end=3))
    def must_not_denoise(*unused, **kwargs):
        raise AssertionError('data targets must not call the native denoiser')
    monkeypatch.setattr(
        'v1.train_subblock_trajectory.denoise_conservative', must_not_denoise)
    working, target, _ = trajectory_sample(object(), row, 4, args)
    assert target.tolist() == [12, 13]
    assert working.tolist() == [[11, 9, 9, 9]]


def test_fully_revealed_trajectory_has_no_loss():
    state = dict(next_cached=False, past=None, start=0, end=2)
    with pytest.raises(ValueError, match='masked token'):
        score_trajectory(
            TargetModel(), (torch.tensor([[1, 2]]), torch.tensor([0, 1]), state), 4, 7)


def test_revealed_errors_cannot_be_hidden_by_masked_predictions(capsys):
    sample = (
        torch.tensor([[0, 1, 7]]),
        torch.tensor([4, 2]),
        dict(next_cached=False, past=None, start=1, end=3),
    )
    # Position 1 is visible but wrong; the next position's prediction is right.
    evaluate(TargetModel(), [sample], 4, SimpleNamespace(mask_id=7), 'fixture')
    result = json.loads(capsys.readouterr().out)
    assert result['masked_accuracy'] == 1.0
    assert result['revealed_accuracy'] == 0.0
    assert result['one_step_native_accuracy'] == 0.5
    assert result['one_step_native_exact_windows'] == 0
    assert result['one_step_native_correct_prefix'] == 0.0


def test_trace_preserves_real_tokens_and_cache_before_later_mutation():
    from transformers.cache_utils import DynamicCache

    class CacheModel:
        def __init__(self):
            self.calls = 0

        def __call__(self, input_ids, past_key_values, block_past_key_values=None,
                     replace_position=None, **kwargs):
            self.calls += 1
            batch, length = input_ids.shape
            cache = block_past_key_values or DynamicCache()
            value = torch.full((batch, 1, length, 1), float(self.calls))
            cache.update(value, value, 0)
            logits = torch.full((batch, length, 32), 0.0)
            if self.calls == 1:
                logits[0, 2, 8] = 0.1
            elif length == 4:
                logits[0, 1:3, 8] = 0.1
            else:
                logits[:, :, 8] = 0.1
            return SimpleNamespace(logits=logits, block_past_key_values=cache)

    traces = []
    result, _, _ = denoise_subblock_prefix(
        CacheModel(), torch.full((1, 4), 9), None, 9,
        small_block_size=4, threshold=2.0, commit_threshold=1.1,
        prompt_length=2, trace_hook=traces.append, capture_states=True)
    assert not (result[:, 2:] == 9).any()
    assert traces
    assert torch.equal(traces[0]['working'][:, 2:4], traces[0]['tokens'])
    assert traces[0]['next_cached'] is False
    assert cache_max_difference(
        traces[0]['block_past'], clone_cache(traces[0]['block_past'])) == 0.0
    cached_keys = traces[0]['block_past'].layers[0].keys
    assert cached_keys.shape[2] == 4
    assert cached_keys.flatten()[0].item() == 1.0


def test_partial_trajectory_uses_recorded_cached_decoder_state(monkeypatch):
    row = {'ids': [1] * 40, 'supervised': [True] * 40}
    args = SimpleNamespace(
        window=4, context=0, mask_id=9, teacher_threshold=.9,
        trajectory_steps=1, commit_threshold=.5, stable_age=0,
        state_policy='first')
    monkeypatch.setattr(
        'v1.train_subblock_trajectory.supervised_window',
        lambda *unused, **kwargs: dict(
        ids=torch.ones(8, dtype=torch.long), prefix=torch.ones((1, 2), dtype=torch.long),
        block=torch.full((1, 8), 9), block_start=0, context_start=0,
        start=2, end=6, prompt_length=2, active_end=6))
    monkeypatch.setattr(
        'v1.train_subblock_trajectory.denoise_conservative',
        lambda *unused, **kwargs: (torch.arange(8)[None], 1, None))
    partial = torch.tensor([[9, 9, 5, 9, 9, 9, 9, 9]])
    block_past = object()
    monkeypatch.setattr(
        'v1.train_subblock_trajectory.denoise_subblock_prefix',
        lambda *unused, **kwargs: kwargs['trace_hook'](dict(
            working=partial, next_cached=True, block_past=block_past,
            start=2, steps=1, advance=0)))
    working, target, state = trajectory_sample(object(), row, 8, args)
    assert torch.equal(working, partial)
    assert target.tolist() == [2, 3, 4, 5]
    assert state['next_cached']
    assert state['block_past'] is block_past
    assert (state['start'], state['end']) == (2, 6)


def test_later_subblock_cannot_supervise_completed_current_window(monkeypatch):
    row = {'ids': [1] * 40, 'supervised': [True] * 40}
    args = SimpleNamespace(
        window=4, context=0, mask_id=9, teacher_threshold=.9,
        trajectory_steps=1, commit_threshold=.5, stable_age=0,
        state_policy='first')
    monkeypatch.setattr(
        'v1.train_subblock_trajectory.supervised_window',
        lambda *unused, **kwargs: dict(
        ids=torch.ones(8, dtype=torch.long), prefix=torch.ones((1, 2), dtype=torch.long),
        block=torch.full((1, 8), 9), block_start=0, context_start=0,
        start=2, end=6, prompt_length=2, active_end=6))
    monkeypatch.setattr(
        'v1.train_subblock_trajectory.denoise_conservative',
        lambda *unused, **kwargs: (torch.arange(8)[None], 1, None))
    monkeypatch.setattr(
        'v1.train_subblock_trajectory.denoise_subblock_prefix',
        lambda *unused, **kwargs: kwargs['trace_hook'](dict(
            working=torch.full((1, 8), 9), next_cached=False,
            start=6, steps=1)))
    assert trajectory_sample(object(), row, 8, args) is None


def test_error_policy_selects_actual_revealed_native_mismatch(monkeypatch):
    row = {'ids': [1] * 40, 'supervised': [True] * 40}
    args = SimpleNamespace(
        window=4, context=0, mask_id=9, teacher_threshold=.9,
        trajectory_steps=1, commit_threshold=.5, stable_age=0,
        state_policy='errors')
    monkeypatch.setattr(
        'v1.train_subblock_trajectory.supervised_window',
        lambda *unused, **kwargs: dict(
        ids=torch.ones(8, dtype=torch.long), prefix=torch.ones((1, 2), dtype=torch.long),
        block=torch.full((1, 8), 9), block_start=0, context_start=0,
        start=2, end=6, prompt_length=2, active_end=6))
    monkeypatch.setattr(
        'v1.train_subblock_trajectory.denoise_conservative',
        lambda *unused, **kwargs: (torch.arange(8)[None], 1, None))

    def decode(*unused, **kwargs):
        kwargs['trace_hook'](dict(
            working=torch.tensor([[9, 9, 2, 9, 9, 9, 9, 9]]),
            next_cached=True, block_past=None, start=2, steps=1, advance=0))
        kwargs['trace_hook'](dict(
            working=torch.tensor([[9, 9, 5, 9, 9, 9, 9, 9]]),
            next_cached=True, block_past=None, start=2, steps=2, advance=2))

    monkeypatch.setattr('v1.train_subblock_trajectory.denoise_subblock_prefix', decode)
    working, _, state = trajectory_sample(object(), row, 8, args)
    assert working[0, 2] == 5
    assert state['trajectory_step'] == 2
    assert state['advance'] == 2
