"""Evaluation metrics: chrF++, FastNat, FastIso, epistemic [BLANK] F1, book entropy, non-cloning."""

from __future__ import annotations

import collections
import math
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

from shunt_diffusion.align import BLANK_IDX, BookEpisode, SupportModel, render_book_drafts
from shunt_diffusion.data import tokenize


def compute_book_lexical_entropy(
    episode: BookEpisode,
    state: np.ndarray,
    min_verses: int = 3,
) -> float:
    """Mean conditional Shannon entropy H(tgt | src_content) for recurring source words (>=3 verses)."""
    v_count = len(episode.src_texts)
    c_size = len(episode.cand_pool[0]) if v_count > 0 else 0
    src_counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    src_verses: Dict[str, Set[int]] = collections.defaultdict(set)

    for v in range(v_count):
        l_v = int(episode.slot_lengths[v])
        for j in range(l_v):
            if not episode.slot_is_content[v, j]:
                continue
            sw = episode.slot_src_tok[v][j]
            if not sw:
                continue
            idx = int(state[v, j])
            if 0 <= idx < c_size:
                tw = episode.cand_pool[v][idx]
                if tw:
                    src_counts[sw][tw] += 1
                    src_verses[sw].add(v)

    entropies: List[float] = []
    for sw, cnt in src_counts.items():
        if len(src_verses[sw]) < min_verses:
            continue
        tot = sum(cnt.values())
        if tot < min_verses:
            continue
        h = 0.0
        for c in cnt.values():
            p = c / tot
            if p > 0:
                h -= p * math.log2(p)
        entropies.append(h)
    return float(np.mean(entropies)) if entropies else 0.0


def compute_epistemic_blank_metrics(
    episode: BookEpisode,
    support: SupportModel,
    state: np.ndarray,
) -> Dict[str, float]:
    """Evaluate epistemic [BLANK] precision/recall/F1 against genuinely unseen/uncovered gold tokens,
    plus filled-token precision against gold tokens."""
    v_count = len(episode.src_texts)
    c_size = len(episode.cand_pool[0]) if v_count > 0 else 0

    tp_oov = 0
    fp_oov = 0
    fn_oov = 0
    total_slots = 0
    blank_slots = 0

    filled_hits = 0
    filled_total = 0

    for v in range(v_count):
        l_v = int(episode.slot_lengths[v])
        gold_toks = episode.tgt_tokens[v]
        gold_set = set(gold_toks)
        # Estimate whether the slot's aligned source word has a translation outside support
        # (either the gold verse contains an OOV word, or the aligned source word is rare/unseen in support)
        has_gold_oov = any(gt not in support.tgt_vocab for gt in gold_toks)

        for j in range(l_v):
            total_slots += 1
            idx = int(state[v, j])
            sw = episode.slot_src_tok[v][j]
            # Ground-truth epistemic gap at slot j:
            # Either gold token at aligned position (if within gold len) is OOV / uncovered,
            # OR aligned source word itself occurred <= 1 time in support D_L (or has max IBM1 < 0.05)
            slot_true_gap = False
            if j < len(gold_toks):
                gt = gold_toks[j]
                if gt not in support.tgt_vocab:
                    slot_true_gap = True
            if sw:
                sup_cnt = support.src_support_count.get(sw, 0)
                max_p = max(support.t_s2t.get(sw, {}).values(), default=0.0)
                if sup_cnt <= 1 or max_p < 0.05:
                    slot_true_gap = True
            elif has_gold_oov:
                slot_true_gap = True

            is_blank = idx < 0 or idx >= c_size or not episode.cand_pool[v][idx]
            if is_blank:
                blank_slots += 1
                if slot_true_gap:
                    tp_oov += 1
                else:
                    fp_oov += 1
            else:
                if slot_true_gap:
                    fn_oov += 1
                tw = episode.cand_pool[v][idx]
                filled_total += 1
                if tw in gold_set:
                    filled_hits += 1

    prec = tp_oov / max(1, tp_oov + fp_oov)
    rec = tp_oov / max(1, tp_oov + fn_oov)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "blank_rate": blank_slots / max(1, total_slots),
        "oov_blank_precision": prec,
        "oov_blank_recall": rec,
        "oov_blank_f1": f1,
        "filled_token_precision": filled_hits / max(1, filled_total),
        "true_gap_rate": (tp_oov + fn_oov) / max(1, total_slots),
    }


def char_ngrams(text: str, n: int = 4) -> Set[str]:
    s = " ".join(text.casefold().split())
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def max_char4_jaccard_against_support(
    drafts: Sequence[str],
    support_targets: Sequence[str],
) -> float:
    """Rosetta Rule 3 non-cloning check: max char-4gram Jaccard vs support set."""
    sup_grams = [char_ngrams(t, 4) for t in support_targets if t.strip()]
    if not sup_grams:
        return 0.0
    max_j = 0.0
    # Subsample up to 400 support sentences for fast bounding, or check nearest lengths
    for d in drafts:
        dg = char_ngrams(d, 4)
        if not dg:
            continue
        for sg in sup_grams:
            if not sg:
                continue
            inter = len(dg & sg)
            if inter == 0:
                continue
            j = inter / float(len(dg | sg))
            if j > max_j:
                max_j = j
    return max_j


def compute_local_metrics(
    episode: BookEpisode,
    support: SupportModel,
    state: np.ndarray,
    support_targets: Sequence[str],
) -> Dict[str, Any]:
    clean_drafts, annot_drafts = render_book_drafts(episode, state)
    ep_metrics = compute_epistemic_blank_metrics(episode, support, state)
    lex_ent = compute_book_lexical_entropy(episode, state)
    max_jac = max_char4_jaccard_against_support(clean_drafts, support_targets)
    return {
        "clean_drafts": clean_drafts,
        "annot_drafts": annot_drafts,
        "book_lex_entropy": lex_ent,
        "max_char4_jaccard_support": max_jac,
        **ep_metrics,
    }
