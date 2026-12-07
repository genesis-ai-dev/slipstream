"""Stage 2: Language-agnostic Hierarchical Shunting Masked-Diffusion Model (PyTorch MPS)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from shunt_diffusion.align import BLANK_IDX, F_DYN, F_STATIC, MAX_SLOTS


class ExplicitMHA(nn.Module):
    """Explicit float32 Pre-Norm Multi-Head Attention (MPS-safe, supports attention bias)."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,  # [B, N, D]
        key_padding_mask: Optional[torch.Tensor] = None,  # [B, N] True = VALID
        attn_bias: Optional[torch.Tensor] = None,  # [H, N, N] or [B, H, N, N]
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, N, H, Hd]
        q = q.transpose(1, 2)  # [B, H, N, Hd]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_bias is not None:
            if attn_bias.dim() == 3:
                scores = scores + attn_bias.unsqueeze(0)
            else:
                scores = scores + attn_bias

        if key_padding_mask is not None:
            invalid = (~key_padding_mask).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(invalid, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class ExplicitCrossMHA(nn.Module):
    """Explicit float32 Multi-Head Cross-Attention (MPS-safe, supports attention bias)."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        q_in: torch.Tensor,  # [B, Nq, D]
        kv_in: torch.Tensor,  # [B, Nk, D]
        key_padding_mask: Optional[torch.Tensor] = None,  # [B, Nk] True = VALID
        attn_bias: Optional[torch.Tensor] = None,  # [H, Nq, Nk] or [B, H, Nq, Nk]
    ) -> torch.Tensor:
        bsz, n_q, _ = q_in.shape
        n_k = kv_in.shape[1]
        q = self.q_proj(q_in).view(bsz, n_q, self.nhead, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(kv_in).view(bsz, n_k, 2, self.nhead, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)  # [B, H, Nk, Hd]
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_bias is not None:
            if attn_bias.dim() == 3:
                scores = scores + attn_bias.unsqueeze(0)
            else:
                scores = scores + attn_bias

        if key_padding_mask is not None:
            invalid = (~key_padding_mask).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(invalid, -1e9)

        attn = F.softmax(scores, dim=-1)
        attn = self.drop(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, n_q, self.d_model)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """Pre-Norm explicit Transformer block."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_ff: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = ExplicitMHA(d_model, nhead, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop1(self.attn(h, key_padding_mask=valid_mask, attn_bias=attn_bias))
        x = x + self.ffn(self.norm2(x))
        return x


class ContextualShuntBlock(nn.Module):
    """Vaswani-style Decoder block: Bidirectional Self-Attn -> Contextual Cross-Attn -> FFN."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_ff: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = ExplicitMHA(d_model, nhead, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = ExplicitCrossMHA(d_model, nhead, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        ctx_kv: Optional[torch.Tensor] = None,
        ctx_valid: Optional[torch.Tensor] = None,
        ctx_bias: Optional[torch.Tensor] = None,
        use_macro: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h1 = self.norm1(x)
        x = x + self.drop1(self.self_attn(h1, key_padding_mask=valid_mask))

        if use_macro and ctx_kv is not None:
            ctx_out = self.drop2(
                self.cross_attn(
                    self.norm_q(x),
                    self.norm_kv(ctx_kv),
                    key_padding_mask=ctx_valid,
                    attn_bias=ctx_bias,
                )
            )
            x = x + ctx_out
        else:
            ctx_out = torch.zeros_like(x)

        x = x + self.ffn(self.norm3(x))
        return x, ctx_out


class HierarchicalShuntDiffuser(nn.Module):
    """Zero-language-ID two-level (Micro Slot <-> Macro Book) masked diffusion model.

    Factorizes candidate selection (`cand_logits: [V, L, C]`) from epistemic abstention
    (`blank_logits: [V, L]`) and adds a Macro Remask Critic (`remask_logits: [V, L]`).
    """

    def __init__(
        self,
        d_model: int = 192,
        nhead: int = 6,
        dim_ff: int = 512,
        dropout: float = 0.1,
        max_slots: int = MAX_SLOTS,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.max_slots = max_slots

        # Slot encoder:
        # 5 state scalars (is_masked, is_blank, conf, norm_pos, step_t)
        # + 18 current candidate (static 12 + dyn 6)
        # + 8 candidate pool summary stats = 31 dims
        slot_in_dim = 5 + F_STATIC + F_DYN + 8
        self.slot_in_proj = nn.Sequential(
            nn.Linear(slot_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Embedding(max_slots, d_model)

        # Micro Rank (2 layers)
        self.micro_layers = nn.ModuleList(
            [TransformerBlock(d_model, nhead, dim_ff, dropout) for _ in range(2)]
        )

        # Macro Rank pooling + 2 book-level layers with source-discourse attention bias
        self.pool_attn = nn.Linear(d_model, 1)
        self.verse_summary_proj = nn.Linear(4, d_model)
        self.macro_layers = nn.ModuleList(
            [TransformerBlock(d_model, nhead, dim_ff, dropout) for _ in range(2)]
        )
        self.macro_src_alpha = nn.Parameter(torch.ones(2, nhead) * 1.5)

        # Gated Macro -> Micro broadcast
        self.macro_proj = nn.Linear(d_model, d_model)
        self.macro_gate = nn.Linear(d_model * 2, d_model)

        # Micro refinement layer after Macro shunt
        self.refine_layer = TransformerBlock(d_model, nhead, dim_ff, dropout)

        # Candidate encoder + pointer scoring (bottleneck 20->64->192 + relational prior)
        cand_in_dim = F_STATIC + F_DYN
        self.cand_encoder = nn.Sequential(
            nn.Linear(cand_in_dim, 64),
            nn.GELU(),
            nn.Linear(64, d_model),
        )
        self.cand_direct = nn.Linear(cand_in_dim, 1)
        with torch.no_grad():
            prior_w = torch.tensor(
                [
                    2.0, 1.4, 0.2, 1.0, 0.7, 0.0, 0.0, 0.0, 0.1, 0.0, 0.5, 0.0,
                    0.6, 0.5, 0.25, -1.8, 1.1, -0.9, -1.2, -0.9,
                ],
                dtype=torch.float32,
            )
            self.cand_direct.weight.copy_(prior_w.unsqueeze(0))
            self.cand_direct.bias.zero_()

        self.slot_query_proj = nn.Linear(d_model, d_model)

        # Epistemic [BLANK] binary abstention head:
        # Input: [z_final(d_model), 8 pool summary stats, top1_cand_prob, cand_entropy]
        self.blank_head = nn.Sequential(
            nn.Linear(d_model + 10, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

        # Macro Remask Critic Head:
        # Input: [z_final(d_model), h_macro(d_model), cur_cand_static(12), cur_cand_dyn(6)]
        self.remask_head = nn.Sequential(
            nn.Linear(d_model * 2 + F_STATIC + F_DYN, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    @staticmethod
    def _pool_summary(
        static_feats: torch.Tensor,
        dyn_feats: torch.Tensor,
        slot_sup_log: torch.Tensor,
    ) -> torch.Tensor:
        """Compute [V, L, 8] language-agnostic grounding summary across candidate pool."""
        valid = static_feats[..., 11]
        max_loc = static_feats[..., 0].max(dim=-1).values
        s2t_vals = static_feats[..., 1]
        max_s2t = s2t_vals.max(dim=-1).values
        top2 = torch.topk(s2t_vals, k=min(2, s2t_vals.shape[-1]), dim=-1).values
        s2t_margin = top2[..., 0] - (top2[..., 1] if top2.shape[-1] > 1 else 0.0)
        max_t2s = static_feats[..., 3].max(dim=-1).values
        max_nbr = static_feats[..., 10].max(dim=-1).values
        max_cons = dyn_feats[..., 4].max(dim=-1).values
        valid_frac = valid.mean(dim=-1)
        return torch.stack(
            [
                max_loc,
                max_s2t,
                max_t2s,
                max_nbr,
                max_cons,
                slot_sup_log,
                s2t_margin,
                valid_frac,
            ],
            dim=-1,
        )

    def forward(
        self,
        static_feats: torch.Tensor,  # [V, L, C, 12]
        dyn_feats: torch.Tensor,  # [V, L, C, 8]
        state: torch.Tensor,  # [V, L] int64 (-1=MASK, 0..C-1, C=BLANK)
        slot_mask: torch.Tensor,  # [V, L] bool
        slot_conf: torch.Tensor,  # [V, L] float32
        slot_sup_log: torch.Tensor,  # [V, L] float32
        step_t: float,
        a_src: torch.Tensor,  # [V, V] float32
        use_macro: bool = True,
        slot_src_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        v_count, max_slots, c_size, _ = static_feats.shape
        device = static_feats.device

        is_masked = (state < 0).float()
        is_blank = (state == BLANK_IDX).float()
        has_cand = (state >= 0) & (state < c_size)
        safe_idx = torch.where(has_cand, state, torch.zeros_like(state))

        cand_all = torch.cat([static_feats, dyn_feats], dim=-1)  # [V, L, C, 18]
        gather_idx = safe_idx.unsqueeze(-1).unsqueeze(-1).expand(v_count, max_slots, 1, cand_all.shape[-1])
        cur_cand_feats = torch.gather(cand_all, dim=2, index=gather_idx).squeeze(2)
        cur_cand_feats = cur_cand_feats * has_cand.unsqueeze(-1).float()

        lengths = slot_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
        pos_ids = torch.arange(max_slots, device=device)
        norm_pos = (pos_ids.unsqueeze(0).float() / (lengths - 1.0).clamp(min=1.0)).clamp(0.0, 1.0)
        step_tensor = torch.full((v_count, max_slots), float(step_t), device=device, dtype=torch.float32)

        pool_sum = self._pool_summary(static_feats, dyn_feats, slot_sup_log)  # [V, L, 8]

        slot_in = torch.cat(
            [
                is_masked.unsqueeze(-1),
                is_blank.unsqueeze(-1),
                slot_conf.unsqueeze(-1),
                norm_pos.unsqueeze(-1),
                step_tensor.unsqueeze(-1),
                cur_cand_feats,
                pool_sum,
            ],
            dim=-1,
        )  # [V, L, 31]

        if max_slots <= self.max_slots:
            pos_vecs = self.pos_emb(pos_ids)
        else:
            w_t = self.pos_emb.weight.t().unsqueeze(0)
            pos_vecs = F.interpolate(w_t, size=max_slots, mode="linear", align_corners=True).squeeze(0).t()
        z = self.slot_in_proj(slot_in) + pos_vecs.unsqueeze(0)
        z = z * slot_mask.unsqueeze(-1).float()

        # 1. Micro Rank
        for layer in self.micro_layers:
            z = layer(z, valid_mask=slot_mask)

        # 2. Macro Rank (Book-level shunt)
        if use_macro and v_count > 0:
            attn_w = self.pool_attn(z).squeeze(-1)
            attn_w = attn_w.masked_fill(~slot_mask, -1e9)
            attn_p = F.softmax(attn_w, dim=-1).unsqueeze(-1)
            u_pool = torch.sum(z * attn_p, dim=1)

            v_len_f = lengths.squeeze(-1)
            mean_conf = (slot_conf * slot_mask.float()).sum(dim=-1) / v_len_f
            mask_frac = (is_masked * slot_mask.float()).sum(dim=-1) / v_len_f
            blank_frac = (is_blank * slot_mask.float()).sum(dim=-1) / v_len_f
            len_norm = v_len_f / float(self.max_slots)
            v_summary = torch.stack([mean_conf, mask_frac, blank_frac, len_norm], dim=-1)

            u = (u_pool + self.verse_summary_proj(v_summary)).unsqueeze(0)
            v_valid = slot_mask.any(dim=-1).unsqueeze(0)
            for l_idx, layer in enumerate(self.macro_layers):
                bias = self.macro_src_alpha[l_idx].view(self.nhead, 1, 1) * a_src.unsqueeze(0)
                u = layer(u, valid_mask=v_valid, attn_bias=bias)
            h_macro = u.squeeze(0)
            h_macro_exp = h_macro.unsqueeze(1).repeat(1, max_slots, 1)
            h_macro_proj = self.macro_proj(h_macro).unsqueeze(1).repeat(1, max_slots, 1)
            gate = torch.sigmoid(self.macro_gate(torch.cat([z, h_macro_exp], dim=-1)))
            z_fused = z + gate * h_macro_proj
        else:
            h_macro_exp = torch.zeros_like(z)
            z_fused = z

        # 3. Micro Refinement
        z_final = self.refine_layer(z_fused, valid_mask=slot_mask)

        # 4. C-way Candidate pointer logits
        cand_emb = self.cand_encoder(cand_all)  # [V, L, C, D]
        q_slot = self.slot_query_proj(z_final)  # [V, L, D]
        cand_logits = torch.einsum("vld,vlcd->vlc", q_slot, cand_emb) / math.sqrt(self.d_model)
        cand_logits = cand_logits + self.cand_direct(cand_all).squeeze(-1)

        valid_cand = static_feats[..., 11] > 0.5
        cand_logits = cand_logits.masked_fill(~valid_cand, -1e9)

        # 5. Epistemic [BLANK] binary abstention logit (sees candidate probs & entropy)
        cand_probs_det = F.softmax(cand_logits.detach(), dim=-1)
        top1_prob = cand_probs_det.max(dim=-1).values
        cand_ent = -torch.sum(
            cand_probs_det * torch.log(cand_probs_det.clamp(min=1e-9)), dim=-1
        ) / math.log(float(c_size))
        blank_in = torch.cat(
            [z_final, pool_sum, top1_prob.unsqueeze(-1), cand_ent.unsqueeze(-1)], dim=-1
        )
        blank_logits = self.blank_head(blank_in).squeeze(-1)  # [V, L]

        # 6. Macro Remask Critic logit
        remask_in = torch.cat([z_final, h_macro_exp, cur_cand_feats], dim=-1)
        remask_logits = self.remask_head(remask_in).squeeze(-1)  # [V, L]

        return {
            "cand_logits": cand_logits,
            "blank_logits": blank_logits,
            "remask_logits": remask_logits,
            "z_final": z_final,
            "h_macro": h_macro_exp,
        }


class ContextualShuntDiffuser(nn.Module):
    """Unflattened Contextual Cross-Attention hierarchical masked-diffusion model.

    Replaces single-vector verse pooling with Vaswani-style Cross-Attention over
    unflattened discourse-neighbor verse slots + learned book SFL register slots,
    steered by a time-conditioned contextual routing bias `B(t)`.
    """

    def __init__(
        self,
        d_model: int = 192,
        nhead: int = 6,
        dim_ff: int = 512,
        dropout: float = 0.1,
        max_slots: int = MAX_SLOTS,
        num_layers: int = 3,
        top_k_verses: int = 4,
        num_register_slots: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.max_slots = max_slots
        self.num_layers = num_layers
        self.top_k_verses = top_k_verses
        self.num_register_slots = num_register_slots

        slot_in_dim = 5 + F_STATIC + F_DYN + 8
        self.slot_in_proj = nn.Sequential(
            nn.Linear(slot_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pos_emb = nn.Embedding(max_slots, d_model)

        self.layers = nn.ModuleList(
            [ContextualShuntBlock(d_model, nhead, dim_ff, dropout) for _ in range(num_layers)]
        )

        # Learned SFL Book Register Bank (Perceiver-style summary slots)
        self.reg_queries = nn.Parameter(torch.randn(1, num_register_slots, d_model) * 0.02)
        self.reg_norm_q = nn.LayerNorm(d_model)
        self.reg_norm_kv = nn.LayerNorm(d_model)
        self.reg_attn = ExplicitCrossMHA(d_model, nhead, dropout=dropout)

        # Structural rank & relative verse coordinates for memory slots
        self.rank_emb = nn.Embedding(2, d_model)  # 0=neighbor verse slot, 1=book register slot
        self.rel_verse_emb = nn.Embedding(7, d_model)  # buckets <=-3,-2,-1,0,+1,+2,>=+3

        # Continuous time-conditioned contextual routing bias MLPs per layer:
        # [t, 1-t] -> [nhead, 4] for (w_disc, w_rel, w_conf, w_reg)
        self.time_bias_mlps = nn.ModuleList()
        for _ in range(num_layers):
            l1 = nn.Linear(2, 32)
            l2 = nn.Linear(32, nhead * 4)
            with torch.no_grad():
                nn.init.normal_(l2.weight, mean=0.0, std=0.02)
                init_bias = torch.tensor([0.6, 0.8, 0.5, 0.3], dtype=torch.float32).repeat(nhead)
                l2.bias.copy_(init_bias)
            self.time_bias_mlps.append(nn.Sequential(l1, nn.GELU(), l2))

        # Candidate encoder + pointer scoring (shared architecture with HierarchicalShuntDiffuser)
        cand_in_dim = F_STATIC + F_DYN
        self.cand_encoder = nn.Sequential(
            nn.Linear(cand_in_dim, 64),
            nn.GELU(),
            nn.Linear(64, d_model),
        )
        self.cand_direct = nn.Linear(cand_in_dim, 1)
        with torch.no_grad():
            prior_w = torch.tensor(
                [
                    2.0, 1.4, 0.2, 1.0, 0.7, 0.0, 0.0, 0.0, 0.1, 0.0, 0.5, 0.0,
                    0.6, 0.5, 0.25, -1.8, 1.1, -0.9, -1.2, -0.9,
                ],
                dtype=torch.float32,
            )
            self.cand_direct.weight.copy_(prior_w.unsqueeze(0))
            self.cand_direct.bias.zero_()

        self.slot_query_proj = nn.Linear(d_model, d_model)

        self.blank_head = nn.Sequential(
            nn.Linear(d_model + 10, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.remask_head = nn.Sequential(
            nn.Linear(d_model * 2 + F_STATIC + F_DYN, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    @staticmethod
    def _select_neighbor_verses(
        a_src: torch.Tensor,  # [V, V]
        top_k_verses: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Select top-K discourse + local neighbor verses per verse (excluding self)."""
        v_count = a_src.shape[0]
        if v_count <= 1 or top_k_verses <= 0:
            return None, None, None

        k_eff = min(top_k_verses, v_count - 1)
        device = a_src.device
        idx = torch.arange(v_count, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # v - u; >0 means u precedes v
        prox = 0.35 * torch.exp(-diff.abs().float() / 3.0)
        score = a_src + prox
        eye = torch.eye(v_count, device=device, dtype=torch.bool)
        score = score.masked_fill(eye, -1e9)

        _, nbr_idx = torch.topk(score, k=k_eff, dim=-1)  # [V, k_eff]
        nbr_a_src = torch.gather(a_src, dim=1, index=nbr_idx)  # [V, k_eff]

        # Relative verse buckets: u - v clamped to [-3, +3] -> shifted to [0..6]
        rel = (nbr_idx - idx.unsqueeze(1)).clamp(-3, 3) + 3
        return nbr_idx, nbr_a_src, rel

    @torch.no_grad()
    def inspect_time_weights(
        self,
        t_values: Tuple[float, ...] = (1.0, 0.7, 0.4, 0.1),
    ) -> Dict[str, List[float]]:
        """Return mean routing weights across layers/heads at each step t."""
        device = next(self.parameters()).device
        out: Dict[str, List[float]] = {
            "t": [float(t) for t in t_values],
            "w_disc": [],
            "w_rel": [],
            "w_conf": [],
            "w_reg": [],
        }
        for t in t_values:
            t_in = torch.tensor([[float(t), 1.0 - float(t)]], device=device, dtype=torch.float32)
            layer_ws = [mlp(t_in).view(self.nhead, 4).mean(dim=0) for mlp in self.time_bias_mlps]
            mean_w = torch.stack(layer_ws, dim=0).mean(dim=0)
            out["w_disc"].append(float(mean_w[0].item()))
            out["w_rel"].append(float(mean_w[1].item()))
            out["w_conf"].append(float(mean_w[2].item()))
            out["w_reg"].append(float(mean_w[3].item()))
        return out

    def _build_context_bank(
        self,
        z: torch.Tensor,  # [V, L, D]
        slot_mask: torch.Tensor,  # [V, L]
        slot_conf: torch.Tensor,  # [V, L]
        is_masked: torch.Tensor,  # [V, L]
        a_src: torch.Tensor,  # [V, V]
        nbr_idx: Optional[torch.Tensor],
        nbr_a_src: Optional[torch.Tensor],
        nbr_rel: Optional[torch.Tensor],
        slot_src_ids: Optional[torch.Tensor],
        step_t: float,
        layer_idx: int,
        ablate_register: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        v_count, l_len, d_model = z.shape
        device = z.device

        t_in = z.new_tensor([[float(step_t), 1.0 - float(step_t)]])
        w = self.time_bias_mlps[layer_idx](t_in).view(self.nhead, 4)
        w_disc, w_rel, w_conf, w_reg = w[:, 0], w[:, 1], w[:, 2], w[:, 3]

        reg_exp: Optional[torch.Tensor] = None
        reg_valid: Optional[torch.Tensor] = None
        reg_bias: Optional[torch.Tensor] = None
        if not ablate_register:
            z_flat = z.reshape(1, v_count * l_len, d_model)
            mask_flat = slot_mask.reshape(1, v_count * l_len)
            if mask_flat.any():
                reg = self.reg_queries + self.reg_attn(
                    self.reg_norm_q(self.reg_queries),
                    self.reg_norm_kv(z_flat),
                    key_padding_mask=mask_flat,
                )
            else:
                reg = self.reg_queries

            rank1 = self.rank_emb(torch.ones(1, dtype=torch.long, device=device)).unsqueeze(0)
            reg_exp = (reg + rank1).expand(v_count, -1, -1)  # [V, R, D]
            reg_valid = torch.ones((v_count, self.num_register_slots), dtype=torch.bool, device=device)
            reg_bias = w_reg.view(1, self.nhead, 1, 1).expand(
                v_count, self.nhead, l_len, self.num_register_slots
            )

        if nbr_idx is None or nbr_a_src is None or nbr_rel is None:
            if reg_exp is None:
                return None, None, None
            return reg_exp, reg_valid, reg_bias

        k_eff = nbr_idx.shape[1]
        z_nbr = z[nbr_idx]  # [V, k_eff, L, D]
        rel_pos = self.rel_verse_emb(nbr_rel).unsqueeze(2)  # [V, k_eff, 1, D]
        rank0 = self.rank_emb(torch.zeros(1, dtype=torch.long, device=device)).view(1, 1, 1, d_model)
        z_nbr = (z_nbr + rel_pos + rank0).reshape(v_count, k_eff * l_len, d_model)
        nbr_valid = slot_mask[nbr_idx].reshape(v_count, k_eff * l_len)

        disc_feat = (
            nbr_a_src.unsqueeze(-1)
            .expand(v_count, k_eff, l_len)
            .reshape(v_count, 1, k_eff * l_len)
            .expand(v_count, l_len, k_eff * l_len)
        )
        if slot_src_ids is not None:
            nbr_src_ids = slot_src_ids[nbr_idx].reshape(v_count, 1, k_eff * l_len)
            q_src_ids = slot_src_ids.unsqueeze(2)
            rel_feat = ((q_src_ids == nbr_src_ids) & (q_src_ids > 0)).float()
        else:
            rel_feat = z.new_zeros((v_count, l_len, k_eff * l_len))

        nbr_conf_flat = (
            (slot_conf * (1.0 - is_masked))[nbr_idx]
            .reshape(v_count, 1, k_eff * l_len)
            .expand(v_count, l_len, k_eff * l_len)
        )

        nbr_bias = (
            w_disc.view(1, self.nhead, 1, 1) * disc_feat.unsqueeze(1)
            + w_rel.view(1, self.nhead, 1, 1) * rel_feat.unsqueeze(1)
            + w_conf.view(1, self.nhead, 1, 1) * nbr_conf_flat.unsqueeze(1)
        )

        if reg_exp is not None and reg_valid is not None and reg_bias is not None:
            ctx_kv = torch.cat([z_nbr, reg_exp], dim=1)
            ctx_valid = torch.cat([nbr_valid, reg_valid], dim=1)
            ctx_bias = torch.cat([nbr_bias, reg_bias], dim=-1)
        else:
            ctx_kv = z_nbr
            ctx_valid = nbr_valid
            ctx_bias = nbr_bias
        return ctx_kv, ctx_valid, ctx_bias

    def forward(
        self,
        static_feats: torch.Tensor,  # [V, L, C, 12]
        dyn_feats: torch.Tensor,  # [V, L, C, 8]
        state: torch.Tensor,  # [V, L] int64 (-1=MASK, 0..C-1, C=BLANK)
        slot_mask: torch.Tensor,  # [V, L] bool
        slot_conf: torch.Tensor,  # [V, L] float32
        slot_sup_log: torch.Tensor,  # [V, L] float32
        step_t: float,
        a_src: torch.Tensor,  # [V, V] float32
        use_macro: bool = True,
        slot_src_ids: Optional[torch.Tensor] = None,  # [V, L] int64
        ablate_neighbors: bool = False,
        ablate_register: bool = False,
        ablate_rel_bias: bool = False,
    ) -> Dict[str, torch.Tensor]:
        v_count, max_slots, c_size, _ = static_feats.shape
        device = static_feats.device

        is_masked = (state < 0).float()
        is_blank = (state == BLANK_IDX).float()
        has_cand = (state >= 0) & (state < c_size)
        safe_idx = torch.where(has_cand, state, torch.zeros_like(state))

        cand_all = torch.cat([static_feats, dyn_feats], dim=-1)
        gather_idx = safe_idx.unsqueeze(-1).unsqueeze(-1).expand(v_count, max_slots, 1, cand_all.shape[-1])
        cur_cand_feats = torch.gather(cand_all, dim=2, index=gather_idx).squeeze(2)
        cur_cand_feats = cur_cand_feats * has_cand.unsqueeze(-1).float()

        lengths = slot_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
        pos_ids = torch.arange(max_slots, device=device)
        norm_pos = (pos_ids.unsqueeze(0).float() / (lengths - 1.0).clamp(min=1.0)).clamp(0.0, 1.0)
        step_tensor = torch.full((v_count, max_slots), float(step_t), device=device, dtype=torch.float32)

        pool_sum = HierarchicalShuntDiffuser._pool_summary(static_feats, dyn_feats, slot_sup_log)

        slot_in = torch.cat(
            [
                is_masked.unsqueeze(-1),
                is_blank.unsqueeze(-1),
                slot_conf.unsqueeze(-1),
                norm_pos.unsqueeze(-1),
                step_tensor.unsqueeze(-1),
                cur_cand_feats,
                pool_sum,
            ],
            dim=-1,
        )

        if max_slots <= self.max_slots:
            pos_vecs = self.pos_emb(pos_ids)
        else:
            w_t = self.pos_emb.weight.t().unsqueeze(0)
            pos_vecs = F.interpolate(w_t, size=max_slots, mode="linear", align_corners=True).squeeze(0).t()
        z = self.slot_in_proj(slot_in) + pos_vecs.unsqueeze(0)
        z = z * slot_mask.unsqueeze(-1).float()

        nbr_idx: Optional[torch.Tensor] = None
        nbr_a_src: Optional[torch.Tensor] = None
        nbr_rel: Optional[torch.Tensor] = None
        if use_macro and v_count > 0 and not ablate_neighbors:
            nbr_idx, nbr_a_src, nbr_rel = self._select_neighbor_verses(a_src, self.top_k_verses)

        effective_src_ids = None if ablate_rel_bias else slot_src_ids

        last_ctx = torch.zeros_like(z)
        for l_idx, block in enumerate(self.layers):
            if use_macro and v_count > 0:
                ctx_kv, ctx_valid, ctx_bias = self._build_context_bank(
                    z=z,
                    slot_mask=slot_mask,
                    slot_conf=slot_conf,
                    is_masked=is_masked,
                    a_src=a_src,
                    nbr_idx=nbr_idx,
                    nbr_a_src=nbr_a_src,
                    nbr_rel=nbr_rel,
                    slot_src_ids=effective_src_ids,
                    step_t=step_t,
                    layer_idx=l_idx,
                    ablate_register=ablate_register,
                )
            else:
                ctx_kv = ctx_valid = ctx_bias = None

            z, ctx_out = block(
                z,
                valid_mask=slot_mask,
                ctx_kv=ctx_kv,
                ctx_valid=ctx_valid,
                ctx_bias=ctx_bias,
                use_macro=(use_macro and ctx_kv is not None),
            )
            z = z * slot_mask.unsqueeze(-1).float()
            last_ctx = ctx_out * slot_mask.unsqueeze(-1).float()

        z_final = z

        cand_emb = self.cand_encoder(cand_all)
        q_slot = self.slot_query_proj(z_final)
        cand_logits = torch.einsum("vld,vlcd->vlc", q_slot, cand_emb) / math.sqrt(self.d_model)
        cand_logits = cand_logits + self.cand_direct(cand_all).squeeze(-1)

        valid_cand = static_feats[..., 11] > 0.5
        cand_logits = cand_logits.masked_fill(~valid_cand, -1e9)

        cand_probs_det = F.softmax(cand_logits.detach(), dim=-1)
        top1_prob = cand_probs_det.max(dim=-1).values
        cand_ent = -torch.sum(
            cand_probs_det * torch.log(cand_probs_det.clamp(min=1e-9)), dim=-1
        ) / math.log(float(c_size))
        blank_in = torch.cat(
            [z_final, pool_sum, top1_prob.unsqueeze(-1), cand_ent.unsqueeze(-1)], dim=-1
        )
        blank_logits = self.blank_head(blank_in).squeeze(-1)

        remask_in = torch.cat([z_final, last_ctx, cur_cand_feats], dim=-1)
        remask_logits = self.remask_head(remask_in).squeeze(-1)

        return {
            "cand_logits": cand_logits,
            "blank_logits": blank_logits,
            "remask_logits": remask_logits,
            "z_final": z_final,
            "h_macro": last_ctx,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
