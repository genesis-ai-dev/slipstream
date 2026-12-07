"""Stage 2 inference: Micro-only ablation vs. Hierarchical Shunting Diffusion (+ FastIso/FastNat)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from shunt_diffusion.align import (
    BLANK_IDX,
    BookEpisode,
    SupportModel,
    compute_dynamic_features,
    render_book_drafts,
)
from shunt_diffusion.fast_bridge import FastBridgeSession
from shunt_diffusion.metrics import compute_book_lexical_entropy
from shunt_diffusion.stage1_nonneural import ShuntTraceRound, Stage1Result
from shunt_diffusion.stage2_model import (
    ContextualShuntDiffuser,
    HierarchicalShuntDiffuser,
)
from shunt_diffusion.stage2_train import compute_slot_src_ids, compute_slot_sup_log


def load_stage2_model(
    checkpoint_path: str,
    device: torch.device,
) -> torch.nn.Module:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {"d_model": 192, "nhead": 6, "dim_ff": 512, "dropout": 0.1})
    arch = ckpt.get("arch", "pooled")
    if arch == "contextual":
        model: torch.nn.Module = ContextualShuntDiffuser(**cfg)
    else:
        model = HierarchicalShuntDiffuser(**cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device=device, dtype=torch.float32)
    model.eval()
    return model


@torch.no_grad()
def _forward_episode(
    model: torch.nn.Module,
    support: SupportModel,
    episode: BookEpisode,
    state_np: np.ndarray,
    conf_np: np.ndarray,
    sup_log_np: np.ndarray,
    step_t: float,
    device: torch.device,
    use_macro: bool,
    ablate_neighbors: bool = False,
    ablate_register: bool = False,
    ablate_rel_bias: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one neural forward pass, returning (cand_probs [V, L, C], blank_probs [V, L], remask_probs [V, L])."""
    dyn_np = compute_dynamic_features(support, episode, state_np)
    src_ids_np = compute_slot_src_ids(episode)
    v_count, max_slots = state_np.shape
    slot_mask_np = np.zeros((v_count, max_slots), dtype=bool)
    for v in range(v_count):
        slot_mask_np[v, : int(episode.slot_lengths[v])] = True

    static_t = torch.from_numpy(episode.static_feats).to(device=device, dtype=torch.float32)
    dyn_t = torch.from_numpy(dyn_np).to(device=device, dtype=torch.float32)
    state_t = torch.from_numpy(state_np).to(device=device, dtype=torch.long)
    slot_mask_t = torch.from_numpy(slot_mask_np).to(device=device, dtype=torch.bool)
    conf_t = torch.from_numpy(conf_np).to(device=device, dtype=torch.float32)
    sup_log_t = torch.from_numpy(sup_log_np).to(device=device, dtype=torch.float32)
    src_ids_t = torch.from_numpy(src_ids_np).to(device=device, dtype=torch.long)
    a_src_t = torch.from_numpy(episode.a_src).to(device=device, dtype=torch.float32)

    extra_kwargs: Dict[str, Any] = {}
    if isinstance(model, ContextualShuntDiffuser):
        extra_kwargs["ablate_neighbors"] = ablate_neighbors
        extra_kwargs["ablate_register"] = ablate_register
        extra_kwargs["ablate_rel_bias"] = ablate_rel_bias

    out = model(
        static_feats=static_t,
        dyn_feats=dyn_t,
        state=state_t,
        slot_mask=slot_mask_t,
        slot_conf=conf_t,
        slot_sup_log=sup_log_t,
        step_t=step_t,
        a_src=a_src_t,
        use_macro=use_macro,
        slot_src_ids=src_ids_t,
        **extra_kwargs,
    )
    cand_probs = F.softmax(out["cand_logits"], dim=-1).cpu().numpy()
    blank_probs = torch.sigmoid(out["blank_logits"]).cpu().numpy()
    remask_probs = torch.sigmoid(out["remask_logits"]).cpu().numpy()
    return cand_probs, blank_probs, remask_probs


def decode_neural_micro_only(
    model: HierarchicalShuntDiffuser,
    support: SupportModel,
    episode: BookEpisode,
    device: torch.device,
    blank_thresh: float = 0.55,
) -> Stage1Result:
    """Stage 2A: Single-shot neural micro pass (use_macro=False, T=1, no remasking)."""
    v_count, max_slots, _ = episode.static_feats.shape[:3]
    state = np.full((v_count, max_slots), -1, dtype=np.int64)
    conf = np.zeros((v_count, max_slots), dtype=np.float32)
    sup_log_np = compute_slot_sup_log(support, episode)

    cand_probs, blank_probs, _ = _forward_episode(
        model, support, episode, state, conf, sup_log_np, step_t=1.0, device=device, use_macro=False
    )
    preds = cand_probs.argmax(axis=-1)
    for v in range(v_count):
        l_v = int(episode.slot_lengths[v])
        for j in range(l_v):
            c_idx = int(preds[v, j])
            if float(blank_probs[v, j]) >= blank_thresh or not episode.cand_pool[v][c_idx]:
                state[v, j] = BLANK_IDX
            else:
                state[v, j] = c_idx
    return Stage1Result(state=state)


def decode_neural_shunt(
    model: torch.nn.Module,
    support: SupportModel,
    episode: BookEpisode,
    device: torch.device,
    fast_bridge: Optional[FastBridgeSession] = None,
    num_rounds: int = 6,
    blank_thresh: float = 0.55,
    remask_thresh: float = 0.55,
    remask_cap_frac: float = 0.22,
    ablate_neighbors: bool = False,
    ablate_register: bool = False,
    ablate_rel_bias: bool = False,
    disable_remask: bool = False,
) -> Stage1Result:
    """Stage 2B / 2B+Fast: Iterative Micro<->Macro hierarchical masked-diffusion decoding."""
    v_count, max_slots, c_size = episode.static_feats.shape[:3]
    state = np.full((v_count, max_slots), -1, dtype=np.int64)
    slot_conf = np.zeros((v_count, max_slots), dtype=np.float32)
    change_counts = np.zeros((v_count, max_slots), dtype=np.int64)
    sup_log_np = compute_slot_sup_log(support, episode)

    valid_slots = np.zeros((v_count, max_slots), dtype=bool)
    for v in range(v_count):
        valid_slots[v, : int(episode.slot_lengths[v])] = True
    total_valid = int(valid_slots.sum())

    trace: List[ShuntTraceRound] = []
    round1_snapshot: Optional[np.ndarray] = None

    for r in range(1, num_rounds + 1):
        step_t = max(0.05, 1.0 - (r - 1) / float(max(1, num_rounds)))
        cand_probs, blank_probs, _ = _forward_episode(
            model,
            support,
            episode,
            state,
            slot_conf,
            sup_log_np,
            step_t=step_t,
            device=device,
            use_macro=True,
            ablate_neighbors=ablate_neighbors,
            ablate_register=ablate_register,
            ablate_rel_bias=ablate_rel_bias,
        )

        ent = -np.sum(cand_probs * np.log(np.maximum(1e-12, cand_probs)), axis=-1)
        top_c = cand_probs.argmax(axis=-1)
        sorted_p = np.sort(cand_probs, axis=-1)
        cand_margin = sorted_p[..., -1] - sorted_p[..., -2]

        # Cosine unmask schedule
        if r == num_rounds:
            target_commit_frac = 1.0
        else:
            target_commit_frac = 1.0 - math.cos((math.pi * r) / (2.0 * num_rounds))
        target_commit_n = int(round(target_commit_frac * total_valid))

        # Rank currently masked slots: high candidate margin & low blank uncertainty unmask first
        masked_coords: List[Tuple[float, int, int]] = []
        already_decided = 0
        for v in range(v_count):
            l_v = int(episode.slot_lengths[v])
            for j in range(l_v):
                if state[v, j] >= 0:
                    already_decided += 1
                else:
                    rank_score = float(cand_margin[v, j] - 0.8 * blank_probs[v, j])
                    masked_coords.append((rank_score, v, j))

        need_to_commit = max(0, target_commit_n - already_decided)
        if r == num_rounds:
            need_to_commit = len(masked_coords)

        masked_coords.sort(key=lambda x: -x[0])
        for _, v, j in masked_coords[:need_to_commit]:
            c_idx = int(top_c[v, j])
            bp = float(blank_probs[v, j])
            if bp >= blank_thresh or not episode.cand_pool[v][c_idx]:
                state[v, j] = BLANK_IDX
                slot_conf[v, j] = bp
            else:
                state[v, j] = c_idx
                slot_conf[v, j] = float(cand_probs[v, j, c_idx])

        if r == 1:
            round1_snapshot = state.copy()

        # Macro Shunt Remasking on rounds r < num_rounds
        remasked_count = 0
        n_splits = 0
        n_span_flags = 0

        if r < num_rounds and not disable_remask:
            cand_post, blank_post, remask_post = _forward_episode(
                model,
                support,
                episode,
                state,
                slot_conf,
                sup_log_np,
                step_t=max(0.05, step_t - 0.1),
                device=device,
                use_macro=True,
                ablate_neighbors=ablate_neighbors,
                ablate_register=ablate_register,
                ablate_rel_bias=ablate_rel_bias,
            )
            post_top = cand_post.argmax(axis=-1)

            remask_candidates: List[Tuple[float, int, int]] = []
            forced_remask = np.zeros((v_count, max_slots), dtype=bool)

            for v in range(v_count):
                l_v = int(episode.slot_lengths[v])
                for j in range(l_v):
                    cur_c = int(state[v, j])
                    if cur_c < 0 or change_counts[v, j] >= 2:
                        continue
                    r_p = float(remask_post[v, j])
                    disagree_gain = 0.0
                    if 0 <= cur_c < c_size:
                        new_c = int(post_top[v, j])
                        if new_c != cur_c:
                            disagree_gain = float(cand_post[v, j, new_c] - cand_post[v, j, cur_c])
                    if r_p >= remask_thresh or disagree_gain > 0.18:
                        remask_candidates.append((r_p + disagree_gain, v, j))

            # Optional FastIso + FastNat feedback (Stage 2B+Fast)
            if fast_bridge is not None and r >= 2:
                clean_drafts, _ = render_book_drafts(episode, state)
                fb = fast_bridge.shunt_feedback(episode.src_texts, clean_drafts)
                splits = fb.get("termSplits", [])
                n_splits = len(splits)
                split_dominant: Dict[str, str] = {
                    ts["sourceWord"].casefold(): ts["dominantTarget"].casefold()
                    for ts in splits
                    if ts.get("sourceWord") and ts.get("dominantTarget")
                }
                for v in range(v_count):
                    l_v = int(episode.slot_lengths[v])
                    for j in range(l_v):
                        cur_c = int(state[v, j])
                        if 0 <= cur_c < c_size and change_counts[v, j] < 2:
                            sw = episode.slot_src_tok[v][j].casefold()
                            dom = split_dominant.get(sw)
                            if dom and episode.cand_pool[v][cur_c] != dom:
                                forced_remask[v, j] = True

                    v_flags = fb["spanFlags"][v]["flags"]
                    n_span_flags += len(v_flags)
                    if v_flags:
                        clean_to_slot: List[int] = []
                        for j in range(l_v):
                            cur_c = int(state[v, j])
                            if 0 <= cur_c < c_size and episode.cand_pool[v][cur_c]:
                                clean_to_slot.append(j)
                        for fl in v_flags:
                            if fl["kind"] in ("repeat_loop", "char_spike", "swap_calque"):
                                tidx = int(fl["tokenIndex"])
                                if 0 <= tidx < len(clean_to_slot):
                                    sj = clean_to_slot[tidx]
                                    if change_counts[v, sj] < 2:
                                        forced_remask[v, sj] = True

            committed_total = int((valid_slots & (state >= 0)).sum())
            max_remask = max(1, int(round(remask_cap_frac * committed_total)))

            to_remask: List[Tuple[int, int]] = []
            for v in range(v_count):
                l_v = int(episode.slot_lengths[v])
                for j in range(l_v):
                    if forced_remask[v, j]:
                        to_remask.append((v, j))

            remask_candidates.sort(key=lambda x: -x[0])
            for _, v, j in remask_candidates:
                if len(to_remask) >= max_remask:
                    break
                if not forced_remask[v, j]:
                    to_remask.append((v, j))

            for v, j in to_remask[:max_remask]:
                state[v, j] = -1
                slot_conf[v, j] = 0.0
                change_counts[v, j] += 1
                remasked_count += 1

        unmasked_cnt = int((valid_slots & (state >= 0)).sum())
        blank_cnt = int((valid_slots & (state == BLANK_IDX)).sum())
        mean_ent = float(ent[valid_slots].mean()) if total_valid > 0 else 0.0
        lex_ent = compute_book_lexical_entropy(episode, state)
        trace.append(
            ShuntTraceRound(
                round_idx=r,
                unmasked_count=unmasked_cnt,
                total_slots=total_valid,
                remasked_count=remasked_count,
                blank_count=blank_cnt,
                mean_entropy=mean_ent,
                book_lex_entropy=lex_ent,
                fastiso_term_splits=n_splits,
                fastnat_span_flags=n_span_flags,
            )
        )

    revisions: List[Dict[str, Any]] = []
    if round1_snapshot is not None:
        for v in range(v_count):
            l_v = int(episode.slot_lengths[v])
            for j in range(l_v):
                c1 = int(round1_snapshot[v, j])
                c2 = int(state[v, j])
                if c1 != c2 and c1 >= 0:
                    w1 = episode.cand_display[v][c1] if 0 <= c1 < c_size else "[BLANK]"
                    w2 = episode.cand_display[v][c2] if 0 <= c2 < c_size else "[BLANK]"
                    revisions.append(
                        {
                            "vref": episode.vrefs[v],
                            "slot": j,
                            "src_tok": episode.slot_src_tok[v][j],
                            "round1": w1,
                            "final": w2,
                        }
                    )

    return Stage1Result(state=state, trace=trace, revision_examples=revisions)
