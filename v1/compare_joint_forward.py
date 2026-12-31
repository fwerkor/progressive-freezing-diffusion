"""Compare training and generation forward semantics on identical native windows."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from v1.train_batch_joint import make_window, score_batch, teacher_sample


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=16)
    parser.add_argument('--window', type=int, default=8)
    parser.add_argument('--context', type=int, default=128)
    parser.add_argument('--mask-id', type=int, default=151665)
    parser.add_argument('--teacher-threshold', type=float, default=.9)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16).cuda().eval()
    rows = torch.load(args.train, weights_only=True)
    block_size = model.model.bd_size
    samples = [sample for row in rows[-args.rows:]
               if (sample := teacher_sample(model, row, block_size, args)) is not None]
    records = []
    for noisy_cpu, start, target in samples:
        noisy = noisy_cpu[None].cuda()
        output = model(
            input_ids=noisy, use_cache=True, update_past_key_values=False,
            block_size=block_size).logits
        shifted = torch.cat((output[:, :1], output[:, :-1]), dim=1)
        eval_logits = shifted[:, start:start + target.numel()]
        hidden = model.model(
            input_ids=noisy, use_cache=False, block_size=block_size,
        ).last_hidden_state
        joint_logits = model.lm_head(hidden[:, start - 1:start - 1 + target.numel()])
        difference = (eval_logits.float() - joint_logits.float()).abs()
        records.append(dict(
            start=start, length=noisy.shape[1],
            eval_target_agreement=(eval_logits.argmax(-1)[0].cpu() == target).float().mean().item(),
            joint_target_agreement=(joint_logits.argmax(-1)[0].cpu() == target).float().mean().item(),
            eval_joint_prediction_agreement=(eval_logits.argmax(-1) == joint_logits.argmax(-1)).float().mean().item(),
            max_logit_difference=difference.max().item(),
            mean_logit_difference=difference.mean().item(),
        ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(dict(
        windows=len(records),
        eval_accuracy=sum(row['eval_target_agreement'] for row in records) / len(records),
        joint_accuracy=sum(row['joint_target_agreement'] for row in records) / len(records),
        prediction_agreement=sum(row['eval_joint_prediction_agreement'] for row in records) / len(records),
        max_difference=max(row['max_logit_difference'] for row in records),
        mean_difference=sum(row['mean_logit_difference'] for row in records) / len(records),
    )), flush=True)


if __name__ == '__main__':
    main()
