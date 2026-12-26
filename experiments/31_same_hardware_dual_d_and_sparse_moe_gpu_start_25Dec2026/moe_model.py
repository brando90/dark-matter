"""Sparse Mixture-of-Experts (MoE) Transformer (4 experts, top-2 softmax routing, load-balancing aux loss).

Reuses the exact OpenLM Attention, Rotary, LayerNorm, SwiGLU, and initialization conventions from
`experiments/dm4_embedding_ladder/model.py` so only the FFN architecture changes (second architecture family).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import Attention, SwiGLU, _tn, ffn_hidden


class SparseMoEFFN(nn.Module):
    """4-expert top-2 SwiGLU MoE layer with Switch-Transformer load-balancing auxiliary loss."""

    def __init__(self, layer_id: int, dim: int, n_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.layer_id = layer_id
        self.dim = dim
        self.n_experts = n_experts
        self.top_k = top_k
        # Each expert uses half the dense FFN hidden size so top-2 active FFN FLOPs/params match dense!
        self.expert_hidden = ffn_hidden(dim) // 2
        self.router = nn.Linear(dim, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(dim, self.expert_hidden) for _ in range(n_experts)])
        self.last_aux_loss = None

    def reset_parameters(self) -> None:
        _tn(self.router.weight, 1.0 / math.sqrt(self.dim))
        for exp in self.experts:
            _tn(exp.w12.weight, 1.0 / math.sqrt(self.dim))
            _tn(exp.w3.weight, 1.0 / math.sqrt(self.expert_hidden) / math.sqrt(2 * (self.layer_id + 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        x_flat = x.reshape(-1, d)  # (T, d)
        logits = self.router(x_flat)  # (T, E)
        probs = F.softmax(logits.float(), dim=-1)  # (T, E)
        top_vals, top_idx = torch.topk(probs, self.top_k, dim=-1)  # (T, k)
        top_weights = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x.dtype)

        # Switch-Transformer load-balancing aux loss: E * sum_e (f_e * P_e)
        one_hot = F.one_hot(top_idx, num_classes=self.n_experts).float().sum(dim=1) / self.top_k  # (T, E)
        f_e = one_hot.mean(dim=0)
        p_e = probs.mean(dim=0)
        self.last_aux_loss = self.n_experts * torch.sum(f_e * p_e)

        out = torch.zeros_like(x_flat)
        for e_idx, expert in enumerate(self.experts):
            # Find tokens routed to expert e_idx in any of the top_k slots
            mask = (top_idx == e_idx)  # (T, k)
            if not mask.any():
                continue
            tok_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
            w = top_weights[tok_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, tok_idx, expert(x_flat[tok_idx]) * w)
        return out.view(b, s, d)


class MoEBlock(nn.Module):
    def __init__(self, layer_id: int, dim: int, seq_len: int, n_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.attention = Attention(layer_id, dim, seq_len)
        self.feed_forward = SparseMoEFFN(layer_id, dim, n_experts=n_experts, top_k=top_k)
        self.attention_norm = nn.LayerNorm(dim, eps=1e-5)
        self.ffn_norm = nn.LayerNorm(dim, eps=1e-5)

    def reset_parameters(self) -> None:
        self.attention.reset_parameters()
        self.feed_forward.reset_parameters()
        self.attention_norm.reset_parameters()
        self.ffn_norm.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.attention(self.attention_norm(x))
        return h + self.feed_forward(self.ffn_norm(h))


class MoETransformer(nn.Module):
    def __init__(self, width: int, depth: int, vocab: int, tied: bool, seq_len: int = 2048, n_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.width, self.depth, self.vocab, self.tied = width, depth, vocab, tied
        self.n_experts, self.top_k = n_experts, top_k
        self.tok_embeddings = nn.Embedding(vocab, width)
        self.layers = nn.ModuleList([MoEBlock(i, width, seq_len, n_experts=n_experts, top_k=top_k) for i in range(depth)])
        self.norm = nn.LayerNorm(width, eps=1e-5)
        self.output = nn.Linear(width, vocab, bias=False)
        self.reset_parameters()
        if tied:
            self.tok_embeddings.weight = self.output.weight

    def reset_parameters(self) -> None:
        std = 1.0 / math.sqrt(self.width)
        _tn(self.output.weight, std)
        _tn(self.tok_embeddings.weight, std)
        for layer in self.layers:
            layer.reset_parameters()
        self.norm.reset_parameters()

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_embeddings(idx)
        for layer in self.layers:
            x = layer(x)
        return self.output(self.norm(x)).float()

    def aux_loss(self) -> torch.Tensor:
        losses = [layer.feed_forward.last_aux_loss for layer in self.layers if layer.feed_forward.last_aux_loss is not None]
        if not losses:
            return torch.tensor(0.0, device=self.output.weight.device)
        return sum(losses) / len(losses)

    def counts(self) -> dict[str, int]:
        """N_nonemb = active non-embedding params per token (matches dense N_nonemb + router);
        N_nonemb_total = total non-embedding params across all 4 experts + router;
        N_emb = unique embedding parameters.
        """
        eh = ffn_hidden(self.width) // 2
        attn = 4 * self.width ** 2
        router = self.width * self.n_experts
        one_expert = 3 * self.width * eh
        active_nonemb = self.depth * (attn + router + self.top_k * one_expert)
        total_nonemb = self.depth * (attn + router + self.n_experts * one_expert)
        return dict(
            N_nonemb=active_nonemb,
            N_nonemb_total=total_nonemb,
            N_emb=self.vocab * self.width * (1 if self.tied else 2),
        )
