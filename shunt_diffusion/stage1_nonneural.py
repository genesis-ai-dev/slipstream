"""Stage 1: Non-neural verse-only baseline vs. iterative Micro<->Macro shunting diffusion."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from shunt_diffusion.align import (
    BLANK_IDX,
    BOS_TOK,
    CAND_POOL_SIZE,
    BookEpisode,
    SupportModel,
    compute_dynamic_features,
    render_book_drafts,
)
from shunt_diffusion.fast_bridge import FastBridgeSession
from shunt_diffusion.metrics import compute_book_lexical_entropy


@dataclass
class ShuntTraceRound:
    round_idx: int
    unmasked_count: int
    total_slots: int
    remasked_count: int
    blank_count: int
    mean_entropy: float
    book_lex_entropy: float
    fastiso_term_splits: int = 0
    fastnat_span_flags: int = 0


@dataclass
class Stage1Result:
    state: np.ndarray  # [V, L] int64 in 0..C-1 or BLANK_IDX
    trace: List[ShuntTraceRound] = field(default_factory=list)
    revision_examples: List[Dict[str, Any]] = field(default_factory=list)


def _score_candidates_static(
    static_feats: np.ndarray,
    dyn_feats: Optional[np.ndarray] = None,
    use_macro_dyn: bool = False,
) -> np.ndarray:
    """Compute heuristic score [V, L, C] from static (+ optional dynamic) relational features.

    Static indices:
      0: local_s2t, 1: max_s2t, 2: mean_s2t, 3: max_t2s,
      4: pos_align, 5: src_idf, 6: src_support_log, 7: tgt_log_freq,
      8: tgt_zipf_rank, 9: is_closed_class, 10: neighbor_retrieval, 11: valid_mask
    Dynamic indices:
      0: left_bigram, 1: right_bigram, 2: skip_bigram,
      3: repeat_penalty, 4: book_term_consensus, 5: book_term_conflict
    """
    valid = static_feats[..., 11]
    score = (
        2.8 * static_feats[..., 0]
        + 1.8 * static_feats[..., 1]
        + 1.3 * static_feats[..., 3]
        + 0.9 * static_feats[..., 4]
        + 0.7 * static_feats[..., 10]
        + 0.15 * static_feats[..., 8]
    )
    if dyn_feats is not None:
        score = score + (
            0.55 * dyn_feats[..., 0]
            + 0.45 * dyn_feats[..., 1]
            + 0.25 * dyn_feats[..., 2]
            - 2.2 * dyn_feats[..., 3]
        )
        if use_macro_dyn:
            score = score + (
                1.65 * dyn_feats[..., 4]
                - 1.35 * dyn_feats[..., 5]
            )
    score = np.where(valid > 0.5, score, -1e9)
    return score


def _slot_support_logs(support: SupportModel, episode: BookEpisode) -> np.ndarray:
    """Compute [V, L] normalized support log-counts for each slot's aligned source word."""
    v_count, max_slots = episode.static_feats.shape[:2]
    out = np.zeros((v_count, max_slots), dtype=np.float32)
    for v in range(v_count):
        l_v = int(episode.slot_lengths[v])
        for j in range(l_v):
            sw = episode.slot_src_tok[v][j]
            out[v, j] = math.log1p(support.src_support_count.get(sw, 0)) / 8.0 if sw else 0.0
    return out


def _epistemic_gap_score(
    static_feats: np.ndarray,
    chosen_c: np.ndarray,
    slot_sup_logs: np.ndarray,
) -> np.ndarray:
    """Estimate [V, L] epistemic uncertainty in [0, 1] (higher = unseen/ungrounded concept)."""
    chosen_loc = np.take_along_axis(static_feats[..., 0], chosen_c[..., None], axis=-1).squeeze(-1)
    max_loc = static_feats[..., 0].max(axis=-1)
    chosen_s2t = np.take_along_axis(static_feats[..., 1], chosen_c[..., None], axis=-1).squeeze(-1)
    chosen_t2s = np.take_along_axis(static_feats[..., 3], chosen_c[..., None], axis=-1).squeeze(-1)

    # True epistemic gap when the slot's aligned source word is rare/unseen in support
    # AND local IBM1 alignment / reverse translation support is weak.
    raw_gap = (
        2.4 * (0.16 - max_loc)
        + 1.6 * (0.14 - chosen_loc)
        + 2.6 * (0.28 - slot_sup_logs)
        + 1.0 * (0.22 - chosen_s2t)
        + 0.8 * (0.15 - chosen_t2s)
    )
    return 1.0 / (1.0 + np.exp(-np.clip(raw_gap * 2.5, -15.0, 15.0)))


def decode_verse_only(
    support: SupportModel,
    episode: BookEpisode,
    tau_blank: float = 0.58,
) -> Stage1Result:
    """Stage 1A: Single-pass verse-only greedy decoding (no macro shunt, no remasking)."""
    v_count, max_slots, _ = episode.static_feats.shape[:3]
    state = np.full((v_count, max_slots), -1, dtype=np.int64)

    slot_sup_logs = _slot_support_logs(support, episode)
    base_scores = _score_candidates_static(episode.static_feats, dyn_feats=None, use_macro_dyn=False)
    for v in range(v_count):
        l_v = int(episode.slot_lengths[v])
        pool = episode.cand_pool[v]
        prev_tok = BOS_TOK
        for j in range(l_v):
            s_vec = base_scores[v, j].copy()
            for c_idx, tw in enumerate(pool):
                if not tw:
                    continue
                s_vec[c_idx] += 0.55 * support.bigram_log_prob(prev_tok, tw)
                if tw == prev_tok:
                    s_vec[c_idx] -= 2.2
            best_c = int(np.argmax(s_vec))

            gap = float(
                _epistemic_gap_score(
                    episode.static_feats[v : v + 1, j : j + 1],
                    np.array([[best_c]], dtype=np.int64),
                    slot_sup_logs[v : v + 1, j : j + 1],
                )[0, 0]
            )
            if gap >= tau_blank or not pool[best_c]:
                state[v, j] = BLANK_IDX
                prev_tok = BOS_TOK
            else:
                state[v, j] = best_c
                prev_tok = pool[best_c]

    return Stage1Result(state=state)


def decode_shunt_nonneural(
    support: SupportModel,
    episode: BookEpisode,
    fast_bridge: Optional[FastBridgeSession] = None,
    num_rounds: int = 6,
    tau_blank: float = 0.58,
    remask_low_frac: float = 0.15,
) -> Stage1Result:
    """Stage 1B: Iterative Micro<->Macro masked diffusion with FastIso/FastNat remasking."""
    v_count, max_slots, c_size = episode.static_feats.shape[:3]
    state = np.full((v_count, max_slots), -1, dtype=np.int64)
    slot_conf = np.zeros((v_count, max_slots), dtype=np.float32)

    valid_slots = np.zeros((v_count, max_slots), dtype=bool)
    for v in range(v_count):
        valid_slots[v, : int(episode.slot_lengths[v])] = True
    total_valid = int(valid_slots.sum())
    slot_sup_logs = _slot_support_logs(support, episode)

    trace: List[ShuntTraceRound] = []
    round1_snapshot: Optional[np.ndarray] = None

    for r in range(1, num_rounds + 1):
        # 1. Micro (DOWN): compute dynamic features + candidate scores
        dyn = compute_dynamic_features(support, episode, state)
        scores = _score_candidates_static(episode.static_feats, dyn_feats=dyn, use_macro_dyn=True)

        # Softmax over valid candidates for entropy & margin
        shifted = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(np.clip(shifted, -30.0, 0.0))
        probs = probs * episode.static_feats[..., 11]
        probs_sum = np.maximum(1e-12, probs.sum(axis=-1, keepdims=True))
        probs = probs / probs_sum
        ent = -np.sum(probs * np.log(np.maximum(1e-12, probs)), axis=-1)

        top_c = scores.argmax(axis=-1)
        # Confidence = top1 - top2 margin
        sorted_s = np.sort(scores, axis=-1)
        margin = sorted_s[..., -1] - sorted_s[..., -2]
        gap = _epistemic_gap_score(episode.static_feats, top_c, slot_sup_logs)

        # Cosine schedule for target committed fraction
        if r == num_rounds:
            target_commit_frac = 1.0
        else:
            target_commit_frac = 1.0 - math.cos((math.pi * r) / (2.0 * num_rounds))
        target_commit_n = int(round(target_commit_frac * total_valid))

        # Rank masked slots by confidence (higher margin / lower gap first)
        masked_coords: List[Tuple[float, int, int]] = []
        already_decided = 0
        for v in range(v_count):
            l_v = int(episode.slot_lengths[v])
            for j in range(l_v):
                if state[v, j] >= 0:
                    already_decided += 1
                else:
                    rank_score = float(margin[v, j] - 1.5 * gap[v, j])
                    masked_coords.append((rank_score, v, j))

        need_to_commit = max(0, target_commit_n - already_decided)
        if r == num_rounds:
            need_to_commit = len(masked_coords)

        masked_coords.sort(key=lambda x: -x[0])
        for _, v, j in masked_coords[:need_to_commit]:
            c_idx = int(top_c[v, j])
            if float(gap[v, j]) >= tau_blank or not episode.cand_pool[v][c_idx]:
                state[v, j] = BLANK_IDX
                slot_conf[v, j] = float(gap[v, j])
            else:
                state[v, j] = c_idx
                slot_conf[v, j] = float(margin[v, j])

        if r == 1:
            round1_snapshot = state.copy()

        # 2. Macro (UP): Evaluate book-level consistency + optional FastIso/FastNat feedback
        remasked_count = 0
        n_splits = 0
        n_span_flags = 0

        if r < num_rounds:
            # Re-score committed slots under updated dynamic context
            dyn_after = compute_dynamic_features(support, episode, state)
            scores_after = _score_candidates_static(
                episode.static_feats, dyn_feats=dyn_after, use_macro_dyn=True
            )
            remask_mask = np.zeros((v_count, max_slots), dtype=bool)

            # (a) Local dynamic conflict: committed token no longer matches top-1 under macro consensus
            # or has strong book_term_conflict / repeat_penalty
            for v in range(v_count):
                l_v = int(episode.slot_lengths[v])
                for j in range(l_v):
                    cur_c = int(state[v, j])
                    if 0 <= cur_c < c_size:
                        conflict = float(dyn_after[v, j, cur_c, 5])
                        rep = float(dyn_after[v, j, cur_c, 3])
                        best_now = int(scores_after[v, j].argmax())
                        score_gain = float(scores_after[v, j, best_now] - scores_after[v, j, cur_c])
                        if conflict > 0.55 and score_gain > 0.25:
                            remask_mask[v, j] = True
                        elif rep > 0.5:
                            remask_mask[v, j] = True

            # (b) Real FastIso + FastNat feedback on rounds 2..num_rounds-1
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
                    # FastIso termSplit mismatch
                    for j in range(l_v):
                        cur_c = int(state[v, j])
                        if 0 <= cur_c < c_size:
                            sw = episode.slot_src_tok[v][j].casefold()
                            dom = split_dominant.get(sw)
                            if dom and episode.cand_pool[v][cur_c] != dom:
                                remask_mask[v, j] = True
                    # FastNat localizeSpans flags
                    v_flags = fb["spanFlags"][v]["flags"]
                    n_span_flags += len(v_flags)
                    if v_flags:
                        # Map clean token index back to slot index
                        clean_to_slot: List[int] = []
                        for j in range(l_v):
                            cur_c = int(state[v, j])
                            if 0 <= cur_c < c_size and episode.cand_pool[v][cur_c]:
                                clean_to_slot.append(j)
                        for fl in v_flags:
                            if fl["kind"] in ("repeat_loop", "char_spike", "swap_calque"):
                                tidx = int(fl["tokenIndex"])
                                if 0 <= tidx < len(clean_to_slot):
                                    remask_mask[v, clean_to_slot[tidx]] = True

            # (c) Lowest confidence fraction of committed non-blank slots
            committed_confs: List[Tuple[float, int, int]] = []
            for v in range(v_count):
                l_v = int(episode.slot_lengths[v])
                for j in range(l_v):
                    if 0 <= state[v, j] < c_size and not remask_mask[v, j]:
                        committed_confs.append((float(slot_conf[v, j]), v, j))
            committed_confs.sort(key=lambda x: x[0])
            n_low = int(round(remask_low_frac * len(committed_confs)))
            for _, v, j in committed_confs[:n_low]:
                remask_mask[v, j] = True

            # Apply remask (SHUNT back DOWN)
            for v in range(v_count):
                l_v = int(episode.slot_lengths[v])
                for j in range(l_v):
                    if remask_mask[v, j]:
                        state[v, j] = -1
                        slot_conf[v, j] = 0.0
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
