"""Bidirectional Passage <-> Verse Shunting & Multi-Candidate WASM Ensembling.

Uses live ``FastIso`` + ``FastNat`` Rust->WASM passage and span diagnostics via
``FastBridgeSession`` to close the loop between micro-level constrained decoding
and macro-level book consistency:

1. **Bidirectional Shunting (``bidirectional_shunt_book``):**
   - Inspects Round 1 book drafts with ``FastIso.scanPassageDrift`` (term splits,
     shunted `W1+W3` anomaly scores, boundary-shift exclusions) + ``FastIso.localizeSpans``
     (missing terms, foreign tokens) + ``FastNat.localizeSpans`` (repeat loops,
     calques, alien script, char spikes).
   - Upgrades book-level term locks and missing concepts, injects verified sibling
     verse context, selectively re-decodes ONLY flagged verses (with priority
     macro locks + expanded pruned trie), and monotonically accepts improvements.

2. **Multi-Candidate Ensembling (``ensemble_book_candidates``):**
   - Evaluates ``{E1_iso_mbr, E2_iso_stitch, E3_joint_iso_nat, E4_passage_shunted}``
     over any candidate pool (``B_pure``, ``H1``, ``H2``, ``BiShunt_R2``, or multiple
     small models) using ``FastIso.scoreBatch`` + ``FastIso.pickBest`` (with LCS
     lattice stitching + glossary swap) + ``FastNat.scoreBatch`` + 2-pass passage
     coordinate ascent optimizing terminology agreement & 3-verse window isomorphism.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, replace
import math
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from constrained_translation.macro_speculator import _surface_words
from constrained_translation.shunt_hybrid import (
    ShuntBookPlan,
    ShuntPrunedBase,
    build_shunt_pruned_macro_index,
)
from shunt_diffusion.data import tokenize


@dataclass
class BiShuntResult:
    """Outputs and diagnostics from a bidirectional passage <-> verse shunt pass."""

    final_drafts: list[str]
    flagged_indices: list[int]
    accepted_indices: list[int]
    round1_feedback: dict[str, Any]
    round2_feedback: dict[str, Any]
    reshunt_wall_s: float
    reshunt_tokens: int


@dataclass
class EnsembleResult:
    """Outputs and telemetry for E1..E4 ensembling across a book."""

    books: dict[str, list[str]]
    e2_edits_applied: int
    source_arm_histogram: dict[str, int]
    pass_changes: list[int]
    passage_wall_s: float


def _standardize(vals: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size <= 1:
        return np.zeros_like(arr)
    std = float(np.std(arr))
    if std <= 1e-8:
        return arr - float(np.mean(arr))
    return (arr - float(np.mean(arr))) / std


def _cand_composite_score(
    iso_res: float,
    nat_tot: float,
    mbr_score: float,
    loop_penalty: float,
    diagnostics: Sequence[str],
    *,
    iso_z: float,
    nat_z: float,
    mbr_z: float,
) -> float:
    score = 0.50 * iso_z + 0.25 * nat_z + 0.25 * mbr_z
    if loop_penalty < 0.0:
        score -= 10.0 + abs(float(loop_penalty))
    if any("alien" in str(d).lower() or "repeat" in str(d).lower() for d in diagnostics):
        score -= 5.0
    if not math.isfinite(score):
        return -1e6
    return float(score)


def build_upgraded_shunt_plan(
    plan: ShuntBookPlan,
    feedback: Mapping[str, Any],
    drafts: Sequence[str],
    support_vocab: set[str],
    *,
    max_reshunt_frac: float = 0.5,
) -> tuple[
    list[int],
    ShuntBookPlan,
    list[list[tuple[str, str]]],
    list[list[str]],
]:
    """Identify verses needing macro-micro repair and upgrade term locks / candidates.

    Excludes ``boundaryShiftIndices`` (isolated verses that snap back cleanly in W=3)
    and prioritizes low-shunted-score / term-split-minority / FastNat-flagged verses.
    """
    v_count = len(drafts)
    boundary_shifts = {int(i) for i in feedback.get("boundaryShiftIndices", [])}
    shunted_scores = [float(x) for x in feedback.get("shuntedVerseScores", [])]
    if len(shunted_scores) < v_count:
        shunted_scores = [0.0] * v_count

    flagged_reasons: dict[int, float] = {}
    for idx in feedback.get("flaggedVerses", []):
        iv = int(idx)
        if 0 <= iv < v_count and iv not in boundary_shifts:
            flagged_reasons[iv] = min(flagged_reasons.get(iv, 0.0), shunted_scores[iv])

    # Term-split minority verses + dominant attested lock upgrades
    sup_low_map: dict[str, str] = {}
    for w in support_vocab:
        wl = w.lower()
        if wl not in sup_low_map:
            sup_low_map[wl] = w

    upgraded_book_locks = dict(plan.book_term_locks)
    for ts in feedback.get("termSplits", []):
        sw = str(ts.get("sourceWord", "")).strip().lower()
        dom = str(ts.get("dominantTarget", "")).strip()
        form_counts = ts.get("formCounts", {}) or {}
        tot_mentions = sum(int(c) for c in form_counts.values())
        dom_surf = sup_low_map.get(dom.lower()) if dom else None
        if sw and dom_surf and tot_mentions >= 2:
            upgraded_book_locks[sw] = dom_surf
        # Flag verses participating in split if not already clean dominant
        for iv in ts.get("missingIndices", []):
            iv_i = int(iv)
            if 0 <= iv_i < v_count and iv_i not in boundary_shifts:
                flagged_reasons[iv_i] = min(
                    flagged_reasons.get(iv_i, 0.0), shunted_scores[iv_i] - 0.5
                )

    # FastNat loop / low conformalP / calque / alien flags
    span_flags = feedback.get("spanFlags", [])
    for v_idx in range(min(v_count, len(span_flags))):
        sf = span_flags[v_idx]
        conf_p = float(sf.get("conformalP", 1.0))
        flags = sf.get("flags", []) or []
        has_hard = any(
            str(f.get("kind", "")) in ("repeat_loop", "script_alien", "typo_repair", "swap_calque")
            for f in flags
        )
        if has_hard or conf_p <= 0.05:
            if not has_hard and v_idx in boundary_shifts:
                continue
            flagged_reasons[v_idx] = min(
                flagged_reasons.get(v_idx, 0.0), shunted_scores[v_idx] - (2.0 if has_hard else 0.3)
            )

    # Empty drafts always qualify
    for v_idx, txt in enumerate(drafts):
        if not str(txt or "").strip():
            flagged_reasons[v_idx] = -1e6

    # Cap reshunt set cleanly by severity
    max_flag = max(1, int(math.ceil(max_reshunt_frac * max(1, v_count))))
    sorted_flagged = sorted(flagged_reasons.keys(), key=lambda i: flagged_reasons[i])[:max_flag]
    sorted_flagged.sort()

    # Build upgraded per-verse locks + per-verse missing term surfaces
    iso_spans = feedback.get("isoSpans", [])
    per_verse_locks: list[list[tuple[str, str]]] = []
    per_verse_missing: list[list[str]] = []
    per_verse_cands = [list(c) for c in plan.per_verse_candidates]

    for v in range(v_count):
        src_toks = tokenize(plan.src_texts[v], lowercase=True)
        seen_sw: set[str] = set()
        locks_v: list[tuple[str, str]] = []
        # Keep existing Stack B locks first, then add FastIso dominant consensus locks
        for sw, tw in plan.per_verse_term_locks[v]:
            seen_sw.add(sw)
            locks_v.append((sw, upgraded_book_locks.get(sw, tw)))
        for sw in src_toks:
            if sw in upgraded_book_locks and sw not in seen_sw:
                seen_sw.add(sw)
                locks_v.append((sw, upgraded_book_locks[sw]))
        per_verse_locks.append(locks_v)

        missing_v: list[str] = []
        if v < len(iso_spans):
            for mt in iso_spans[v].get("missingTerms", []) or []:
                sw = str(mt.get("sourceTerm", "")).strip().lower()
                exp = str(mt.get("expectedTarget", "")).strip()
                att = sup_low_map.get(exp.lower()) if exp else None
                if att:
                    missing_v.append(att)
                    if att not in per_verse_cands[v]:
                        per_verse_cands[v].append(att)
                    if sw and sw not in seen_sw:
                        seen_sw.add(sw)
                        locks_v.append((sw, att))
        per_verse_missing.append(list(dict.fromkeys(missing_v)))

    upgraded_plan = replace(
        plan,
        book_term_locks=upgraded_book_locks,
        per_verse_term_locks=per_verse_locks,
        per_verse_candidates=per_verse_cands,
    )
    return sorted_flagged, upgraded_plan, per_verse_locks, per_verse_missing


def format_reshunt_prompt(
    base_prompt: str,
    plan: ShuntBookPlan,
    verse_idx: int,
    *,
    missing_terms: Sequence[str] = (),
    prev_clean_pair: Optional[tuple[str, str]] = None,
    include_draft_vocab: bool = True,
    max_glossary: int = 12,
    max_draft_words: int = 18,
) -> str:
    """Format targeted Round-2 repair prompt with upgraded glossary, missing terms, & sibling context."""
    locks = plan.per_verse_term_locks[verse_idx][:max_glossary]
    draft_words = plan.per_verse_picked_words[verse_idx][:max_draft_words] if include_draft_vocab else []
    missing_uniq = list(dict.fromkeys([w for w in missing_terms if w]))[:6]

    lines: list[str] = []
    if prev_clean_pair is not None:
        ps, pt = prev_clean_pair
        if ps.strip() and pt.strip():
            lines.append(f"[Previous clean verse]: {ps.strip()} -> {pt.strip()}")
    if locks:
        lines.append("[Book glossary]: " + ", ".join(f"{sw}={tw}" for sw, tw in locks))
    if missing_uniq:
        lines.append("[Missing key terms]: " + ", ".join(missing_uniq))
    if draft_words:
        lines.append("[Draft vocabulary]: " + " ".join(draft_words))

    if not lines:
        return base_prompt
    hint_block = "\n".join(lines)
    if "[Translation]:" in base_prompt:
        head, tail = base_prompt.rsplit("[Translation]:", 1)
        return f"{head.rstrip()}\n{hint_block}\n[Translation]:{tail}"
    return f"{base_prompt.rstrip()}\n{hint_block}\n"


def bidirectional_shunt_book(
    *,
    decoder: Any,
    plan: ShuntBookPlan,
    pruned_base: ShuntPrunedBase,
    base_prompts: Sequence[str],
    initial_drafts: Sequence[str],
    sources: Sequence[str],
    ex_targets_per_verse: Sequence[Sequence[str]],
    fast_bridge: Any,
    tokenizer: Any,
    support_vocab: set[str],
    chosen_mode: str = "H2",
    max_tokens: int = 140,
    batch_size: int = 25,
    max_reshunt_frac: float = 0.5,
) -> BiShuntResult:
    """Run Round 1 WASM audit -> selective Round 2 re-decode -> monotonic WASM verification."""
    t0 = time.perf_counter()
    drafts_out = [str(d) for d in initial_drafts]
    fb1 = fast_bridge.shunt_feedback(sources, drafts_out)
    flagged_indices, upgraded_plan, _, per_verse_missing = build_upgraded_shunt_plan(
        plan,
        fb1,
        drafts_out,
        support_vocab,
        max_reshunt_frac=max_reshunt_frac,
    )

    if not flagged_indices:
        return BiShuntResult(
            final_drafts=drafts_out,
            flagged_indices=[],
            accepted_indices=[],
            round1_feedback=fb1,
            round2_feedback=fb1,
            reshunt_wall_s=time.perf_counter() - t0,
            reshunt_tokens=0,
        )

    flagged_set = set(flagged_indices)
    clean_prev_pairs: dict[int, Optional[tuple[str, str]]] = {}
    for iv in flagged_indices:
        prev_idx = iv - 1
        if prev_idx >= 0 and prev_idx not in flagged_set and drafts_out[prev_idx].strip():
            clean_prev_pairs[iv] = (sources[prev_idx], drafts_out[prev_idx])
        else:
            clean_prev_pairs[iv] = None

    prompts_f: list[str] = []
    indices_f: list[Any] = []
    ex_f: list[Sequence[str]] = []
    include_draft = chosen_mode == "H2"

    for iv in flagged_indices:
        prompts_f.append(
            format_reshunt_prompt(
                base_prompts[iv],
                upgraded_plan,
                iv,
                missing_terms=per_verse_missing[iv],
                prev_clean_pair=clean_prev_pairs[iv],
                include_draft_vocab=include_draft,
            )
        )
        indices_f.append(
            build_shunt_pruned_macro_index(
                plan=upgraded_plan,
                verse_idx=iv,
                pruned_base=pruned_base,
                retrieved_target_texts=ex_targets_per_verse[iv],
                tokenizer=tokenizer,
                allow_epistemic_blanks=False,
            )
        )
        ex_f.append(ex_targets_per_verse[iv])

    bres = decoder.decode_batch(
        prompts_f,
        indices_f,
        mode="M3a",
        max_tokens=max_tokens,
        retrieved_examples_per_verse=ex_f,
        batch_size=min(max(1, batch_size), len(prompts_f)),
    )
    cand_texts = [r.text for r in bres.results]
    reshunt_tokens = int(sum(r.tokens_generated for r in bres.results))

    # Monotonic WASM verification on the flagged subset
    src_f = [sources[iv] for iv in flagged_indices]
    pairs_f = [[drafts_out[iv], cand_texts[k]] for k, iv in enumerate(flagged_indices)]
    cand_scores = fast_bridge.score_candidates(
        src_f, pairs_f, stitch=False, glossary_swap=False
    )

    accepted: list[int] = []
    for k, iv in enumerate(flagged_indices):
        new_txt = cand_texts[k].strip()
        if not new_txt:
            continue
        if not drafts_out[iv].strip():
            drafts_out[iv] = new_txt
            accepted.append(iv)
            continue
        sc = cand_scores[k]
        iso_0 = sc["iso"][0]
        iso_1 = sc["iso"][1]
        nat_0 = sc["nat"][0]
        nat_1 = sc["nat"][1]
        if float(nat_1.get("loopPenalty", 0.0)) < float(nat_0.get("loopPenalty", 0.0)):
            continue
        if any("alien" in str(d).lower() for d in nat_1.get("diagnostics", [])):
            continue
        q0 = float(iso_0["residual"]) + 0.5 * float(nat_0["total"])
        q1 = float(iso_1["residual"]) + 0.5 * float(nat_1["total"])
        if q1 > q0 + 1e-4:
            drafts_out[iv] = new_txt
            accepted.append(iv)

    fb2 = fast_bridge.shunt_feedback(sources, drafts_out)
    return BiShuntResult(
        final_drafts=drafts_out,
        flagged_indices=flagged_indices,
        accepted_indices=accepted,
        round1_feedback=fb1,
        round2_feedback=fb2,
        reshunt_wall_s=time.perf_counter() - t0,
        reshunt_tokens=reshunt_tokens,
    )


def _compute_book_locks_from_hyps(
    src_texts: Sequence[str],
    hyps: Sequence[str],
    support: Any,
    *,
    exclude_idx: int = -1,
) -> tuple[set[str], dict[str, str]]:
    """Build dominant recurring source -> target surface locks excluding ``exclude_idx``."""
    s_tok = getattr(support, "src_tokenizer", None)
    t_tok = getattr(support, "tgt_tokenizer", None)
    src_toks = [
        s_tok.encode(s) if s_tok is not None else tokenize(s, lowercase=True)
        for s in src_texts
    ]
    hyp_toks = [
        t_tok.encode(h) if t_tok is not None else tokenize(h, lowercase=True)
        for h in hyps
    ]
    df: collections.Counter[str] = collections.Counter()
    idf_vals: list[float] = []
    for toks in src_toks:
        for sw in set(toks):
            df[sw] += 1
        for sw in toks:
            idf_vals.append(support.src_idf.get(sw, support.default_src_idf))
    if not idf_vals:
        return set(), {}
    idf_thresh = float(np.percentile(idf_vals, 35))
    recurring = {
        sw
        for sw, cnt in df.items()
        if cnt >= 2 and support.src_idf.get(sw, support.default_src_idf) >= idf_thresh
    }
    if not recurring:
        return set(), {}

    renders: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for v, (st, ht) in enumerate(zip(src_toks, hyp_toks)):
        if v == exclude_idx:
            continue
        ht_set = set(ht)
        for sw in set(st):
            if sw not in recurring:
                continue
            s2t = support.t_s2t.get(sw, {})
            best_tw = None
            best_p = 0.05
            for hw in ht_set:
                p = s2t.get(hw, 0.0)
                if p > best_p:
                    best_p = p
                    best_tw = hw
            if best_tw is not None:
                renders[sw][best_tw] += 1

    locks: dict[str, str] = {}
    for sw, cnt in renders.items():
        top_tw, top_n = cnt.most_common(1)[0]
        if top_n >= 2:
            locks[sw] = top_tw
    return recurring, locks


def _term_lock_agreement(
    src_text: str,
    cand_text: str,
    locks: dict[str, str],
    support: Any,
) -> float:
    if not locks:
        return 0.0
    s_tok = getattr(support, "src_tokenizer", None)
    t_tok = getattr(support, "tgt_tokenizer", None)
    sws = set(s_tok.encode(src_text) if s_tok is not None else tokenize(src_text, lowercase=True))
    cws = set(t_tok.encode(cand_text) if t_tok is not None else tokenize(cand_text, lowercase=True))
    hits = 0
    applicable = 0
    for sw in sws:
        if sw in locks:
            applicable += 1
            if locks[sw] in cws:
                hits += 1
    if applicable == 0:
        return 0.0
    return float(hits) / float(applicable)


def ensemble_book_candidates(
    *,
    sources: Sequence[str],
    candidate_books_by_name: Mapping[str, Sequence[str]],
    fast_bridge: Any,
    support_model: Any,
) -> EnsembleResult:
    """Evaluate E1 (Iso+MBR), E2 (Iso+Stitch), E3 (Joint Iso+Nat+MBR), E4 (Passage-Shunted)."""
    t0 = time.perf_counter()
    arm_names = list(candidate_books_by_name.keys())
    v_count = len(sources)
    if v_count == 0 or not arm_names:
        return EnsembleResult(
            books={k: [] for k in ("E1_iso_mbr", "E2_iso_stitch", "E3_joint_iso_nat", "E4_passage_shunted")},
            e2_edits_applied=0,
            source_arm_histogram={},
            pass_changes=[],
            passage_wall_s=0.0,
        )

    cands_per_verse: list[list[str]] = [
        [str(candidate_books_by_name[arm][v]) for arm in arm_names]
        for v in range(v_count)
    ]
    scored = fast_bridge.score_candidates(
        sources, cands_per_verse, iso_weight=0.45, stitch=True, glossary_swap=True
    )

    e1_book: list[str] = []
    e2_book: list[str] = []
    e3_book: list[str] = []
    e2_edits = 0
    arm_hist: collections.Counter[str] = collections.Counter()

    # Build expanded per-verse candidate pool (including E2 stitched if novel) for E3 & E4
    pool_texts: list[list[str]] = []
    pool_base_scores: list[list[float]] = []
    pool_labels: list[list[str]] = []

    for v in range(v_count):
        sc = scored[v]
        e1_txt = str(sc["e1IsoMbrText"])
        e2_txt = str(sc["e2StitchText"]) or e1_txt
        e1_book.append(e1_txt)
        e2_book.append(e2_txt)
        e2_edits += int(sc.get("e2EditsApplied", 0))

        iso_list = list(sc["iso"])
        nat_list = list(sc["nat"])
        mbr_list = list(sc.get("mbrScores") or [0.0] * len(iso_list))
        labels = list(arm_names)
        texts = list(cands_per_verse[v])

        # Also deduplicate candidates vs keep original labels cleanly
        if sc.get("stitchedIso") is not None and sc.get("stitchedNat") is not None and e2_txt:
            texts.append(e2_txt)
            labels.append("E2_stitch")
            iso_list.append(sc["stitchedIso"])
            nat_list.append(sc["stitchedNat"])
            mbr_list.append(max(mbr_list) if mbr_list else 0.0)

        iso_z = _standardize([float(x["residual"]) for x in iso_list])
        nat_z = _standardize([float(x["total"]) for x in nat_list])
        mbr_z = _standardize([float(x) for x in mbr_list])

        comb_scores: list[float] = []
        for idx_c in range(len(texts)):
            if not str(texts[idx_c]).strip():
                comb_scores.append(-1e6)
                continue
            diags = list(iso_list[idx_c].get("diagnostics", [])) + list(
                nat_list[idx_c].get("diagnostics", [])
            )
            comb_scores.append(
                _cand_composite_score(
                    float(iso_list[idx_c]["residual"]),
                    float(nat_list[idx_c]["total"]),
                    float(mbr_list[idx_c]),
                    float(nat_list[idx_c].get("loopPenalty", 0.0)),
                    diags,
                    iso_z=float(iso_z[idx_c]),
                    nat_z=float(nat_z[idx_c]),
                    mbr_z=float(mbr_z[idx_c]),
                )
            )
        best_i = int(np.argmax(comb_scores))
        e3_book.append(texts[best_i])
        arm_hist[labels[best_i]] += 1
        pool_texts.append(texts)
        pool_base_scores.append(comb_scores)
        pool_labels.append(labels)

    # E4: 2-pass passage-shunted coordinate ascent optimizing term locks + W=3 window isomorphism
    e4_book = list(e3_book)
    pass_changes: list[int] = []
    for _pass in range(2):
        changes = 0
        for v in range(v_count):
            # Deduplicate top-3 unique candidates by base score for W=3 check
            order = sorted(range(len(pool_texts[v])), key=lambda i: -pool_base_scores[v][i])
            seen_t: set[str] = set()
            top_idxs: list[int] = []
            for idx_c in order:
                txt = pool_texts[v][idx_c].strip()
                if txt and txt not in seen_t:
                    seen_t.add(txt)
                    top_idxs.append(idx_c)
                if len(top_idxs) >= 3:
                    break
            if len(top_idxs) <= 1:
                continue

            _, locks = _compute_book_locks_from_hyps(
                sources, e4_book, support_model, exclude_idx=v
            )
            lo = max(0, v - 1)
            hi = min(v_count, v + 2)
            triplets = []
            for idx_c in top_idxs:
                win_srcs = list(sources[lo:hi])
                win_drfs = list(e4_book[lo:hi])
                win_drfs[v - lo] = pool_texts[v][idx_c]
                triplets.append((win_srcs, win_drfs))
            w3_scores = fast_bridge.score_window3(triplets)
            w3_z = _standardize(w3_scores)

            best_cand_txt = e4_book[v]
            best_total = -1e9
            for j, idx_c in enumerate(top_idxs):
                cand_txt = pool_texts[v][idx_c]
                agree = _term_lock_agreement(sources[v], cand_txt, locks, support_model)
                tot = pool_base_scores[v][idx_c] + 0.35 * agree + 0.25 * float(w3_z[j])
                if tot > best_total:
                    best_total = tot
                    best_cand_txt = cand_txt

            if best_cand_txt != e4_book[v]:
                e4_book[v] = best_cand_txt
                changes += 1
        pass_changes.append(changes)
        if changes == 0:
            break

    return EnsembleResult(
        books={
            "E1_iso_mbr": e1_book,
            "E2_iso_stitch": e2_book,
            "E3_joint_iso_nat": e3_book,
            "E4_passage_shunted": e4_book,
        },
        e2_edits_applied=e2_edits,
        source_arm_histogram=dict(arm_hist),
        pass_changes=pass_changes,
        passage_wall_s=time.perf_counter() - t0,
    )
