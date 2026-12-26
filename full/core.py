"""Full-weight masked diffusion conversion with shared clean context."""

from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

W, P, T = 8, 32, 64
BASE = str(Path(__file__).resolve().parent / "base")
ROOT = Path("runs")


def init(path=BASE, train=False):
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.float32 if train else torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    if model.config.vocab_size == 49152:
        model.resize_token_embeddings(49153, mean_resizing=False)
        with torch.no_grad():
            emb = model.get_input_embeddings().weight
            emb[-1].copy_(emb[:-1].float().mean(0))
    model.config.mask_token_id = 49152
    model.config.use_cache = False
    model.train(train)
    return model


def corpus(split):
    path = ROOT / (split + ".ids")
    if not path.exists():
        cached = Path("data/wikitext2") / (split + ".pt")
        if cached.exists():
            ids = torch.load(cached, weights_only=True)
        else:
            tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
            text = Path("../runs/" + split + ".txt").read_text()
            ids = tok(text, add_special_tokens=False, verbose=False).input_ids
        assert max(ids) < 49152
        torch.tensor(ids, dtype=torch.int32).numpy().tofile(path)
    return (
        torch.from_file(str(path), size=path.stat().st_size // 4, dtype=torch.int32).long().cuda()
    )


def layout(p=P, t=T, w=W):
    # Input positions 0..p-1 precede the first clean anchor at index p.
    assert t % w == 0
    n = p + t
    q = torch.arange(n + t, device="cuda")
    clean = q < n
    pos = torch.where(clean, q, q - t)
    block = (pos - p) // w
    # A noisy row sees clean tokens strictly before its anchor and its own noisy block.
    same = block[:, None] == block[None, :]
    left = pos[None, :] < (p + block[:, None] * w)
    allow = torch.where(
        clean[:, None],
        clean[None, :] & (pos[None, :] <= pos[:, None]),
        (clean[None, :] & left) | (~clean[None, :] & same),
    )
    bias = torch.zeros_like(allow, dtype=torch.float32).masked_fill_(~allow, float("-inf"))
    return dict(
        position_ids=pos[None], attention_mask=bias[None, None], logits_to_keep=t, use_cache=False
    )


def packed(model, batch, z, args):
    # Each anchor is followed by w-1 noisy tokens. Outputs predict the next w targets.
    n = batch.size(1) - 1
    noisy = batch[:, P:n].clone().reshape(-1, W)
    noisy[:, 1:] = z[:, :-1]
    ids = torch.cat((batch[:, :n], noisy.view(len(batch), -1)), dim=1)
    if model.dtype == torch.bfloat16:
        args = dict(args, attention_mask=args["attention_mask"].bfloat16())
    return model(ids, **args).logits.reshape(-1, W, model.config.vocab_size)


def mask_id(model):
    return model.config.vocab_size - 1


def save(model, dest):
    model.save_pretrained(dest, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    tok.add_special_tokens({"mask_token": "<|pfd_mask|>"})
    assert tok.mask_token_id == 49152
    tok.save_pretrained(dest)
