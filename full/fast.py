"""Specialized BF16 CUDA graph backend for Pilot 03. Reuse the original sampler."""

import torch
from graph import Replay
from pfd_kernels import norm, rotate
from torch.nn import functional as F


class FastReplay(Replay):
    """Construct in inference mode on a non-default CUDA stream, as for Replay."""

    def make_cache(self):
        model = self.model
        c = model.config
        dims = (
            c.model_type,
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.intermediate_size,
            c.hidden_act,
            c.vocab_size,
            c.head_dim,
        )
        if (
            dims != ("llama", 576, 9, 3, 1536, "silu", 49153, 64)
            or c.attention_bias
            or c.mlp_bias
            or model.training
            or model.dtype != torch.bfloat16
            or model.device.type != "cuda"
        ):
            raise ValueError(
                "FastReplay requires the Pilot 03 SmolLM2-135M BF16 CUDA inference model"
            )
        base = model.model
        pos = torch.arange(self.limit, device=model.device)[None]
        self.cos, self.sin = base.rotary_emb(base.embed_tokens.weight, pos)
        layers = []
        for layer in base.layers:
            # Preserve separate projections for the one-token AR GEMV.
            mlp = layer.mlp
            gu = (
                None if self.mode == "ar" else torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight])
            )
            # Expand only incoming rows. SDPA can read the nine heads directly.
            kv = torch.zeros((2, 1, 9, self.limit, 64), device=model.device, dtype=model.dtype)
            layers.append((layer, gu, kv[0], kv[1]))
        return layers

    def forward(self, x, pos, anchor):
        w = self.w
        keys = self.keys
        n = pos.numel()
        base = self.model.model
        frontier = torch.where(pos >= anchor, anchor + w - 1, pos)
        allow = keys[None, :] <= frontier[:, None]
        mask = torch.zeros_like(allow, dtype=self.model.dtype).masked_fill_(~allow, -torch.inf)[
            None, None
        ]
        cos = self.cos.index_select(1, pos)
        sin = self.sin.index_select(1, pos)
        h = base.embed_tokens(x)
        for layer, gu, keys_cache, values_cache in self.cache:
            z = norm(h, layer.input_layernorm)
            a = layer.self_attn
            q = rotate(
                a.q_proj(z), a.k_proj(z), a.v_proj(z), cos, sin, pos, keys_cache, values_cache
            )
            att = F.scaled_dot_product_attention(q, keys_cache, values_cache, attn_mask=mask)
            h = h + a.o_proj(att.transpose(1, 2).reshape(1, n, 576))
            z = norm(h, layer.post_attention_layernorm)
            if gu is None:
                g, u = layer.mlp.gate_proj(z), layer.mlp.up_proj(z)
            else:
                g, u = F.linear(z, gu).chunk(2, dim=-1)
            h = h + layer.mlp.down_proj(F.silu(g) * u)
        if n == self.n - w - self.extra:
            return None  # prefill only builds the cache
        return self.model.lm_head(base.norm(h[:, -w:]))[:, :, :49152].float()

    def run(self, p):
        self.prompt.copy_(p)
        self.g0.replay()
        calls = 0
        remaining = self.size
        while remaining > 0:
            # Each replay emits at most w tokens. None of the earlier replays
            # in this group can terminate the request.
            group = (remaining + self.w - 1) // self.w
            for _ in range(group):
                self.g1.replay()
            calls += group
            if calls > self.size:
                raise RuntimeError("decoder failed to advance")
            remaining = self.n + self.size - self.t.item()
        return self.ids[:, self.n : self.n + self.size].clone(), calls, self.edits.clone()
