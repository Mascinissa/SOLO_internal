"""The model (paper, §4.4): an encoder-decoder Transformer of about 2M parameters (Vector2TextTransformer).

Encoder takes a sequence of program vectors (loop-nest pre-order traversal),
decoder autoregressively emits a sequence of semantic schedule tokens.

Architecture:
  - RoPE self-attention (encoder and decoder)
  - Learned PE on top of inputs (RoPE only injects position inside attn)
  - 3-layer GELU src MLP projector (88-dim source has sparse one-hot regions)
  - Mean-pooled summary token prepended to encoder memory
  - Tied output projection (shares weight with target token embedding)
  - Optional dense per-position next-token-type aux head

Anything else is plain norm_first encoder-decoder.
"""
import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------------- positional --------------------------------
class LearnedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pe, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


def _precompute_rope_cache(head_dim: int, max_len: int, base: float = 10000.0):
    assert head_dim % 2 == 0, "RoPE requires even head_dim"
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.einsum("i,j->ij", t, inv_freq)  # (max_len, head_dim/2)
    return freqs.cos(), freqs.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(-2)
    cos_t = cos[:T].to(x.dtype)[None, None, :, :]
    sin_t = sin[:T].to(x.dtype)[None, None, :, :]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.stack([x1 * cos_t - x2 * sin_t, x1 * sin_t + x2 * cos_t], dim=-1)
    return out.flatten(-2)


class RoPESelfAttention(nn.Module):
    """Multi-head self-attention with rotary position embedding on Q/K."""

    def __init__(self, d_model: int, nhead: int, dropout: float, max_len: int = 512):
        super().__init__()
        assert d_model % nhead == 0
        self.h = nhead
        self.hd = d_model // nhead
        assert self.hd % 2 == 0, "RoPE requires even per-head dim"
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout_p = dropout
        cos, sin = _precompute_rope_cache(self.hd, max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x, key_padding_mask=None, is_causal: bool = False):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = _apply_rope(q, self.rope_cos, self.rope_sin)
        k = _apply_rope(k, self.rope_cos, self.rope_sin)

        if key_padding_mask is not None:
            # PyTorch canonicalizes bool padding masks to additive float at the
            # transformer layer boundary; accept either form.
            if key_padding_mask.dtype == torch.bool:
                attn_mask = torch.zeros(B, 1, 1, T, device=x.device, dtype=q.dtype)
                attn_mask = attn_mask.masked_fill(
                    key_padding_mask[:, None, None, :], float("-inf")
                )
            else:
                attn_mask = key_padding_mask[:, None, None, :].to(q.dtype)
            if is_causal:
                causal = torch.triu(
                    torch.full((T, T), float("-inf"), device=x.device, dtype=q.dtype),
                    diagonal=1,
                )
                attn_mask = attn_mask + causal[None, None, :, :]
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.out_proj(out)


class _SelfAttnStub(nn.Module):
    # Stub so nn.TransformerEncoder's fast-path guard can read .batch_first
    # without crashing. Holds no params.
    def __init__(self, batch_first: bool = True):
        super().__init__()
        self.batch_first = batch_first


class RoPEEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(self, d_model, nhead, dim_feedforward, dropout, max_len=512, **kwargs):
        super().__init__(d_model, nhead, dim_feedforward, dropout, **kwargs)
        del self.self_attn
        self.self_attn = _SelfAttnStub(batch_first=kwargs.get("batch_first", True))
        self.self_attn_rope = RoPESelfAttention(d_model, nhead, dropout, max_len)

    def _sa_block(self, x, attn_mask, key_padding_mask, is_causal=False):
        x = self.self_attn_rope(x, key_padding_mask=key_padding_mask, is_causal=False)
        return self.dropout1(x)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        x = src
        x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal)
        x = x + self._ff_block(self.norm2(x))
        return x


class RoPEDecoderLayer(nn.TransformerDecoderLayer):
    def __init__(self, d_model, nhead, dim_feedforward, dropout, max_len=512, **kwargs):
        super().__init__(d_model, nhead, dim_feedforward, dropout, **kwargs)
        del self.self_attn
        self.self_attn = _SelfAttnStub(batch_first=kwargs.get("batch_first", True))
        self.self_attn_rope = RoPESelfAttention(d_model, nhead, dropout, max_len)

    def _sa_block(self, x, attn_mask, key_padding_mask, is_causal=False):
        x = self.self_attn_rope(x, key_padding_mask=key_padding_mask, is_causal=True)
        return self.dropout1(x)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                tgt_is_causal=False, memory_is_causal=False):
        x = tgt
        x = x + self._sa_block(self.norm1(x), tgt_mask, tgt_key_padding_mask, is_causal=tgt_is_causal)
        x = x + self._mha_block(self.norm2(x), memory, memory_mask, memory_key_padding_mask, memory_is_causal)
        x = x + self._ff_block(self.norm3(x))
        return x


def generate_square_subsequent_mask(sz: int, device: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1)


# -------------------------------- main model --------------------------------
class Vector2TextTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.25,
        emb_dropout: float = 0.0,
        src_mlp_hidden: int = 256,
        aux_tgt_type_classes: int = 0,
        tgt_token_types: Optional[List[int]] = None,
        max_pos_len: int = 512,
    ):
        super().__init__()
        self.d_model = d_model
        self.aux_tgt_type_classes = aux_tgt_type_classes

        # Wider 3-layer source projector — sparse one-hot regions in the 88-dim
        # source vectors benefit from extra width before attention.
        self.src_mlp = nn.Sequential(
            nn.Linear(input_dim, src_mlp_hidden),
            nn.GELU(),
            nn.Linear(src_mlp_hidden, src_mlp_hidden),
            nn.GELU(),
            nn.Linear(src_mlp_hidden, d_model),
        )
        self.src_ln = nn.LayerNorm(d_model)
        self.src_pos = LearnedPositionalEncoding(d_model, max_len=max_pos_len)

        self.tgt_tok_emb = nn.Embedding(vocab_size, d_model)
        # Small std so unscaled W gives unit-magnitude logits at init while
        # the sqrt(d_model) input scaling lifts decoder inputs to unit scale.
        nn.init.normal_(self.tgt_tok_emb.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
        self.tgt_pos = LearnedPositionalEncoding(d_model, max_len=max_pos_len)
        self.emb_dropout = nn.Dropout(emb_dropout) if emb_dropout > 0 else nn.Identity()

        enc_layer = RoPEEncoderLayer(
            d_model, nhead, dim_feedforward, dropout,
            max_len=max_pos_len,
            activation="gelu", batch_first=True, norm_first=True,
        )
        dec_layer = RoPEDecoderLayer(
            d_model, nhead, dim_feedforward, dropout,
            max_len=max_pos_len,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_encoder_layers, nn.LayerNorm(d_model)
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer, num_decoder_layers, nn.LayerNorm(d_model)
        )

        # Tied output projection: shares weight with tgt_tok_emb. Bias separate.
        self.gen_bias = nn.Parameter(torch.zeros(vocab_size))

        if aux_tgt_type_classes > 0:
            assert tgt_token_types is not None, \
                "tgt_token_types required when aux_tgt_type_classes > 0"
            self.register_buffer(
                "tok_type_ids", torch.tensor(tgt_token_types, dtype=torch.long)
            )
            self.aux_tgt_type_head = nn.Linear(d_model, aux_tgt_type_classes)

    def _encode(self, src_vecs, src_pad):
        src = self.emb_dropout(self.src_pos(self.src_ln(self.src_mlp(src_vecs))))
        memory = self.encoder(src, src_key_padding_mask=src_pad)
        # Mean-pooled summary token prepended to memory.
        non_pad = (~src_pad).float().unsqueeze(-1)
        denom = non_pad.sum(dim=1).clamp_min(1)
        summary = ((memory * non_pad).sum(dim=1) / denom).unsqueeze(1)
        memory_ext = torch.cat([summary, memory], dim=1)
        pad_prefix = torch.zeros(
            src_pad.size(0), 1, dtype=torch.bool, device=src_pad.device
        )
        src_pad_ext = torch.cat([pad_prefix, src_pad], dim=1)
        return memory_ext, src_pad_ext

    def forward(
        self, src_vecs, src_key_padding_mask, tgt_inp, tgt_key_padding_mask,
        return_aux: bool = False,
    ):
        memory, mem_pad = self._encode(src_vecs, src_key_padding_mask)

        tok_emb = self.tgt_tok_emb(tgt_inp) * math.sqrt(self.d_model)
        tgt = self.emb_dropout(self.tgt_pos(tok_emb))
        T = tgt_inp.size(1)

        out = self.decoder(
            tgt, memory,
            tgt_mask=generate_square_subsequent_mask(T, tgt.device),
            tgt_is_causal=True,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=mem_pad,
        )
        logits = F.linear(out, self.tgt_tok_emb.weight, self.gen_bias)
        if return_aux and self.aux_tgt_type_classes > 0:
            aux_logits = self.aux_tgt_type_head(out)
            return logits, aux_logits
        return logits

