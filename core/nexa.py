"""Experimental Nivalis core; legacy PadLM remains unchanged."""
from dataclasses import dataclass
from functools import lru_cache
import torch
from torch import nn
from torch.nn import functional as F

@dataclass
class NexaConfig:
    vocab_size: int = 4096
    context: int = 2048
    dim: int = 256
    layers: int = 4
    heads: int = 8
    kv_heads: int = 2
    hidden: int = 704

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5)).to(x.dtype) * self.weight

def _angles(d, length, offset, device, dtype):
    inv = 10000 ** (-torch.arange(0, d, 2, device=device, dtype=torch.float32) / d)
    phase = torch.arange(offset, offset + length, device=device).float()[:, None] * inv
    return phase.cos().to(dtype), phase.sin().to(dtype)


# One fixed training shape, shared by Q/K across blocks. Never cache activations.
_cached_angles = lru_cache(maxsize=1)(_angles)


def rope(x, offset, fast=False):
    angles = _cached_angles if fast else _angles
    c, s = angles(x.size(-1), x.size(-2), offset, x.device, x.dtype)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a*c-b*s, a*s+b*c), dim=-1).flatten(-2)


def _attention(q, keys, values, offset, fast):
    if fast:
        return F.scaled_dot_product_attention(q, keys, values, is_causal=True)
    # Cached decoding needs the offset-aware mask.
    mask = torch.arange(keys.size(-2), device=q.device)[None, :] <= torch.arange(
        offset, offset + q.size(-2), device=q.device)[:, None]
    scores = (q.float() @ keys.float().transpose(-2, -1)) * (q.size(-1) ** -0.5)
    scores = scores.masked_fill(~mask, float("-inf"))
    return (scores.softmax(dim=-1) @ values.float()).to(q.dtype)


@lru_cache(maxsize=1)
def _future_mask(length, device):
    return torch.ones((length, length), dtype=torch.bool, device=device).triu_(1)


def _blocked_attention(q, keys, values):
    """Exact causal attention for square prefill, without the SDPA backend."""
    length = q.size(-2)
    mask = _future_mask(length, q.device)
    scale = q.size(-1) ** -0.5
    parts = []
    # Each query block only needs the prefix through its last row.
    for start in range(0, length, 128):
        end = min(start + 128, length)
        scores = q[..., start:end, :].float() @ keys[..., :end, :].float().transpose(-2, -1)
        scores.mul_(scale).masked_fill_(mask[start:end, :end], float("-inf"))
        parts.append(scores.softmax(dim=-1) @ values[..., :end, :].float())
    return torch.cat(parts, dim=-2).to(q.dtype)


def enable_blocked_training(model):
    for block in model.blocks:
        block.attn.fast = False
        block.attn.blocked = True
    print("Fast mode: blocked attention + RoPE cache (no SDPA)", flush=True)


class SDPACheckError(RuntimeError):
    """The optional attention backend could not pass its startup check."""


def enable_fast_training(model, length, batch=1):
    """Check the device's causal SDPA forward and backward before opting in."""
    if not hasattr(F, "scaled_dot_product_attention"):
        raise SDPACheckError("SDPA unavailable")
    c = model.config
    shape = (batch, c.heads, length, c.dim // c.heads)
    device = model.embed.weight.device
    gen = torch.Generator().manual_seed(17)
    q, k, v, grad = [torch.randn(shape, generator=gen).to(device) for _ in range(4)]
    inputs = [x.requires_grad_() for x in (q, k, v)]
    def check(fast):
        out = _attention(*inputs, 0, fast)
        return (out.detach(), *torch.autograd.grad(out, inputs, grad))
    reference = check(False)
    try:
        candidate = check(True)
    except RuntimeError as exc:
        raise SDPACheckError(f"SDPA execution failed: {exc}") from exc
    for name, ref, actual in zip(("output", "dQ", "dK", "dV"), reference, candidate):
        if not torch.isfinite(ref).all():
            raise RuntimeError(f"Non-finite reference attention {name}")
        close = torch.isclose(ref, actual, rtol=2e-4, atol=2e-5)
        if not close.all():
            difference = (actual - ref).abs().max().item()
            raise SDPACheckError(
                f"SDPA {name} mismatch: {(~close).sum().item()}/{close.numel()} "
                f"values, max_abs_error={difference:.6g}")
    for block in model.blocks:
        block.attn.fast = True
    print("Fast mode: causal SDPA forward/backward OK, RoPE cache enabled", flush=True)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fast = False
        self.blocked = False
        self.h, self.k, self.d = c.heads, c.kv_heads, c.dim // c.heads
        self.q = nn.Linear(c.dim, self.h*self.d, bias=False)
        self.kv = nn.Linear(c.dim, 2*self.k*self.d, bias=False)
        self.out = nn.Linear(c.dim, c.dim, bias=False)

    def forward(self, x, past=None):
        b,t,_ = x.shape
        offset = 0 if past is None else past[0].size(-2)
        fast = self.fast and past is None
        blocked = self.blocked and past is None
        q = rope(self.q(x).view(b,t,self.h,self.d).transpose(1,2), offset, fast or blocked)
        k,v = self.kv(x).chunk(2, dim=-1)
        k = rope(k.reshape(b,t,self.k,self.d).transpose(1,2), offset, fast or blocked)
        v = v.reshape(b,t,self.k,self.d).transpose(1,2)
        if past is not None:
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
        keys = k.repeat_interleave(self.h//self.k, dim=1)
        values = v.repeat_interleave(self.h//self.k, dim=1)
        y = (_blocked_attention(q, keys, values) if blocked else
             _attention(q, keys, values, offset, fast))
        return self.out(y.transpose(1,2).reshape(b,t,-1)), (k,v)

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.n1,self.n2 = RMSNorm(c.dim),RMSNorm(c.dim)
        self.attn = Attention(c)
        self.gate = nn.Linear(c.dim,c.hidden,bias=False)
        self.up = nn.Linear(c.dim,c.hidden,bias=False)
        self.down = nn.Linear(c.hidden,c.dim,bias=False)

    def forward(self,x,past=None):
        y,cache = self.attn(self.n1(x),past)
        x = x+y
        y = self.n2(x)
        return x+self.down(F.silu(self.gate(y))*self.up(y)),cache

class Nexa(nn.Module):
    def __init__(self,c):
        super().__init__()
        if min(c.vocab_size,c.context,c.dim,c.layers,c.heads,c.kv_heads,c.hidden)<=0 or c.dim%c.heads or c.heads%c.kv_heads or (c.dim//c.heads)%2:
            raise ValueError("Invalid Nivalis configuration")
        self.config = c
        self.embed = nn.Embedding(c.vocab_size,c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.dim)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=0.02)

    def forward(self,ids,targets=None,cache=None,use_cache=False):
        if cache is not None and len(cache)!=len(self.blocks):
            raise ValueError("Invalid cache length")
        offset = 0 if cache is None else cache[0][0].size(-2)
        if ids.size(1)==0 or offset+ids.size(1)>self.config.context:
            raise ValueError("Invalid context length")
        x = self.embed(ids)
        new_cache = []
        for i,block in enumerate(self.blocks):
            x,kv = block(x,None if cache is None else cache[i])
            if use_cache:
                new_cache.append(kv)
        logits = F.linear(self.norm(x),self.embed.weight)
        loss = None if targets is None else F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1),ignore_index=-100)
        return logits,loss,new_cache if use_cache else None
