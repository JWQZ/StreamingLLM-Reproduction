"""Block evaluation of the StreamingLLM cache policy in Transformers 4.33."""

from contextlib import contextmanager
from functools import partial

import torch
from torch.nn import functional as F
from transformers.models.falcon.modeling_falcon import FalconAttention
from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXAttention
from transformers.models.llama.modeling_llama import LlamaAttention, rotate_half
from transformers.models.mpt.modeling_mpt import MptAttention


def project(module, hidden):
    batch, length, _ = hidden.shape
    if isinstance(module, LlamaAttention):
        query = module.q_proj(hidden).view(batch, length, module.num_heads, module.head_dim)
        key = module.k_proj(hidden).view(batch, length, module.num_key_value_heads, module.head_dim)
        value = module.v_proj(hidden).view_as(key)
        return query, key, value, module.o_proj
    if isinstance(module, FalconAttention):
        query, key, value = module._split_heads(module.query_key_value(hidden))
        return query, key, value, module.dense
    if isinstance(module, GPTNeoXAttention):
        fused = module.query_key_value(hidden).view(batch, length, module.num_attention_heads, 3 * module.head_size)
        query, key, value = fused.split(module.head_size, dim=-1)
        return query, key, value, module.dense
    fused = module.Wqkv(hidden).view(batch, length, 3, module.n_heads, module.head_dim)
    query, key, value = fused.unbind(dim=2)
    return query, key, value, module.out_proj


def with_rope(tensor, indices, inverse_freq):
    if not indices.numel():
        return tensor
    angles = indices.float()[:, None] * inverse_freq.float()[None, :]
    angles = torch.cat((angles, angles), dim=-1)
    cos, sin = angles.cos().to(tensor.dtype), angles.sin().to(tensor.dtype)
    rotary_dim = cos.shape[-1]
    rotating, rest = tensor[..., :rotary_dim], tensor[..., rotary_dim:]
    rotated = rotating * cos + rotate_half(rotating) * sin
    return torch.cat((rotated, rest), dim=-1) if rest.shape[-1] else rotated


def mpt_slopes(heads, device):
    rounded = 1 << (heads - 1).bit_length()
    powers = torch.arange(1, rounded + 1, device=device, dtype=torch.float32) * (8.0 / rounded)
    slopes = 2.0 ** -powers
    if heads != rounded:
        slopes = torch.cat((slopes[1::2], slopes[::2]))[:heads]
    return slopes.view(1, heads, 1, 1)


class BlockAttention:
    def __init__(self, model, cache_size=None, sinks=0, fresh=False):
        self.model = model
        self.cache_size = cache_size
        self.sinks = sinks
        self.fresh = fresh
        self.previous = {}
        self.modules = []
        self.position = 0
        self.inverse_freqs = {}
        self.slopes = None

    def prepare(self, length, device):
        self.query_positions = torch.arange(self.position, self.position + length, device=device)
        if self.cache_size is None or self.position <= self.cache_size:
            prefix = torch.arange(self.position, device=device)
        else:
            prefix = torch.cat((
                torch.arange(self.sinks, device=device),
                torch.arange(self.position - self.cache_size + self.sinks, self.position, device=device),
            ))
        self.positions = torch.cat((prefix, self.query_positions))
        self.sink_count = min(self.sinks, self.position + length)
        self.key_limit = self.query_positions if self.cache_size is None else self.query_positions.clamp(max=self.cache_size)
        allowed = self.positions[None, :] <= self.query_positions[:, None]
        if self.cache_size is not None:
            left_edge = self.query_positions - (self.cache_size - self.sinks)
            allowed &= (self.positions[None, :] < self.sinks) | (self.positions[None, :] >= left_edge[:, None])
        self.allowed = allowed
        self.key_positions_local = self.positions[self.sink_count:]
        self.local_origin = max(0, self.position - (self.cache_size or self.position) + self.sink_count)

    def inverse_freq(self, module, dim, device):
        if dim not in self.inverse_freqs:
            theta = getattr(self.model.config, 'rope_theta', 10000.0)
            self.inverse_freqs[dim] = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
        return self.inverse_freqs[dim]

    def attention(self, module, hidden_states, *args, **kwargs):
        batch, length, _ = hidden_states.shape
        query, key, value, output = project(module, hidden_states)
        query, key, value = [x.transpose(1, 2) for x in (query, key, value)]
        if module in self.previous:
            previous_key, previous_value = self.previous[module]
            key = torch.cat((previous_key, key), dim=2)
            value = torch.cat((previous_value, value), dim=2)
        if not self.fresh:
            self.previous[module] = self.trim(key), self.trim(value)
        multiplier = query.shape[1] // key.shape[1]
        if multiplier != 1 and key.shape[1] != 1:
            key = key.repeat_interleave(multiplier, dim=1)
            value = value.repeat_interleave(multiplier, dim=1)
        dim = query.shape[-1]
        if isinstance(module, MptAttention):
            if self.slopes is None:
                self.slopes = mpt_slopes(query.shape[1], query.device)
            local_distance = self.positions[None, :] - self.query_positions[:, None]
            sink_distance = self.positions[None, :] - self.key_limit[:, None]
            distance = torch.where(self.positions[None, :] < self.sinks, sink_distance, local_distance)
            bias = (self.slopes * distance).to(query.dtype)
            bias = bias.masked_fill(~self.allowed, torch.finfo(query.dtype).min)
            context = F.scaled_dot_product_attention(query, key, value, attn_mask=bias, scale=module.softmax_scale)
        else:
            rotary_dim = module.rotary_ndims if isinstance(module, GPTNeoXAttention) else dim
            inverse_freq = self.inverse_freq(module, rotary_dim, query.device)
            local_query = with_rope(query, self.query_positions - self.local_origin, inverse_freq)
            local_key = with_rope(key[:, :, self.sink_count:], self.key_positions_local - self.local_origin, inverse_freq)
            if self.sink_count:
                # Use compact cache positions for sinks and relative offsets for recent tokens.
                # Both dot-products use the same softmax denominator.
                sink_query = with_rope(query, self.key_limit, inverse_freq)
                sink_key = with_rope(key[:, :, :self.sink_count], self.positions[:self.sink_count], inverse_freq)
                scale = dim ** -0.5
                # Scale queries before the FP16 dot-products to avoid overflow before softmax.
                sink_logits = (sink_query * scale) @ sink_key.transpose(-1, -2)
                local_logits = (local_query * scale) @ local_key.transpose(-1, -2)
                logits = torch.cat((sink_logits, local_logits), dim=-1)
                logits.masked_fill_(~self.allowed, torch.finfo(logits.dtype).min)
                context = torch.softmax(logits, dim=-1, dtype=torch.float32).to(value.dtype) @ value
            else:
                mask = None if self.fresh else self.allowed
                context = F.scaled_dot_product_attention(local_query, local_key, value, attn_mask=mask, is_causal=self.fresh)
        result = output(context.transpose(1, 2).reshape(batch, length, -1))
        if isinstance(module, (FalconAttention, GPTNeoXAttention)):
            return result, None
        return result, None, None

    def trim(self, tensor):
        if self.cache_size is None or tensor.shape[2] <= self.cache_size:
            return tensor
        recent = tensor[:, :, -(self.cache_size - self.sinks):]
        return torch.cat((tensor[:, :, :self.sinks], recent), dim=2) if self.sinks else recent.contiguous()

    @contextmanager
    def install(self):
        try:
            for module in self.model.modules():
                if isinstance(module, (LlamaAttention, FalconAttention, GPTNeoXAttention, MptAttention)):
                    self.modules.append((module, module.forward))
                    module.forward = partial(self.attention, module)
            if not self.modules:
                raise RuntimeError('No compatible attention layers found')
            yield self
        finally:
            for module, original in self.modules:
                module.forward = original
            self.modules.clear()
            self.previous.clear()

    def hidden(self, ids):
        self.prepare(ids.shape[1], ids.device)
        hidden = self.model.base_model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
        if not self.fresh:
            self.position += ids.shape[1]
        return hidden
