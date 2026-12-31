"""Offline AR teacher disagreement on native diffusion windows.

AR is an offline teacher/baseline only. It never verifies generated PFD tokens.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.train_batch_joint import make_window, teacher_sample


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ar-model', required=True)
    parser.add_argument('--diffusion-model', required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=64)
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--context', type=int, default=128)
    parser.add_argument('--mask-id', type=int, default=151665)
    parser.add_argument('--teacher-threshold', type=float, default=.9)
    args = parser.parse_args()
    diffusion = AutoModelForCausalLM.from_pretrained(
        args.diffusion_model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    rows = torch.load(args.train, weights_only=True)
    block_size = diffusion.model.bd_size
    samples = [(row, sample, make_window(
        row, block_size, args.window, args.context, args.mask_id, 'cpu'))
        for row in rows[-args.rows:]
        if (sample := teacher_sample(diffusion, row, block_size, args)) is not None]
    del diffusion
    torch.cuda.empty_cache()
    ar = AutoModelForCausalLM.from_pretrained(
        args.ar_model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    records = []
    for row, (noisy, start, native_target), window in samples:
        prefix = noisy[:start].cuda()[None]
        target = native_target.cuda()
        ar_logits = []
        current = prefix
        for _ in range(target.numel()):
            logits = ar(current, use_cache=False).logits[:, -1].float()
            ar_logits.append(logits)
            current = torch.cat((current, logits.argmax(-1, keepdim=True)), dim=1)
        ar_logits = torch.stack(ar_logits, dim=1)[0]
        ar_target = ar_logits.argmax(-1)
        # make_window returns (noisy, relative_block_start, global_start, end).
        # Its start is already a source-row coordinate; only the native target
        # slice uses the relative block start.
        row_start = start
        data_target = torch.as_tensor(row['ids'])[row_start:row_start + target.numel()].cuda()
        if data_target.numel() != target.numel():
            raise ValueError('native window and source-row target coordinates diverged')
        conditional = ar(prefix, use_cache=False).logits[0, -1:].float()
        conditional = conditional.expand(target.numel(), -1)
        conditional_target = conditional.argmax(-1)
        records.append(dict(
            start=start, native_target=native_target.tolist(),
            ar_target=ar_target.cpu().tolist(), data_target=data_target.cpu().tolist(),
            ar_native_agreement=(ar_target == target).float().mean().item(),
            conditional_data_agreement=(conditional_target == data_target).float().mean().item(),
            conditional_native_agreement=(conditional_target == target).float().mean().item(),
            ar_data_agreement=(ar_target == data_target).float().mean().item(),
            native_data_agreement=(target == data_target).float().mean().item(),
            ar_native_kl=torch.nn.functional.kl_div(
                torch.nn.functional.log_softmax(ar_logits, dim=-1),
                torch.nn.functional.one_hot(target, ar_logits.shape[-1]).float(),
                reduction='batchmean').item(),
        ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(dict(
        windows=len(records),
        ar_native_agreement=sum(row['ar_native_agreement'] for row in records) / len(records),
        ar_data_agreement=sum(row['ar_data_agreement'] for row in records) / len(records),
        native_data_agreement=sum(row['native_data_agreement'] for row in records) / len(records),
        conditional_data_agreement=sum(row['conditional_data_agreement'] for row in records) / len(records),
        conditional_native_agreement=sum(row['conditional_native_agreement'] for row in records) / len(records),
    )), flush=True)


if __name__ == '__main__':
    main()
