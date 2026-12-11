"""constrained_translation.shunt_hybrid — Stack B × Stack A Hybrid Planner.

Runs Stack B's hierarchical shunting diffusion planner once per book (~200 ms,
zero target leakage ``use_gold_lengths=False``) to extract:
  1. Per-verse top-48 shunted target candidates & chosen draft words.
  2. Book-wide recurring source->target term locks (chapter/book terminology).
  3. Calibrated epistemic ``[___:<concept>]`` gap flags.

That structured plan is then consumed by Stack A's ``FastBatchedMacroDecoder``
under two hybrid configurations:
  - ``H1_shunt_pruned_trie``: Prunes each verse's ``MacroUnitIndex`` trie from
    6,000 flat NT words down to ~250–400 grounded words (Stack B candidates +
    book term locks + Zipf glue + retrieved words), promoting term locks and
    slot picks into priority macro drafts.
  - ``H2_shunt_guided_realizer``: Same Stack B-pruned trie PLUS compact
    ``[Book glossary]`` and ``[Draft vocabulary]`` conditioning in the prompt.
"""

from __future__ import annotations

import collections
import hashlib
import pickle
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from constrained_translation.grammar_builder import _infer_require_spaces
from constrained_translation.macro_speculator import (
    MacroCandidate,
    MacroUnitIndex,
    TokenTrie,
    _encode_clean,
    _surface_words,
)
from constrained_translation.vocab_extractor import _split_punctuation
from shunt_diffusion.align import SupportModel, build_book_episode, render_book_drafts
from shunt_diffusion.data import tokenize
from shunt_diffusion.sfl_tokenizer import SFLTokenizer


_BLANK_RE = re.compile(r"\[___:[^\]]+\]")


@dataclass
class ShuntBookPlan:
    """Book-level plan produced by Stack B with zero gold-target leakage."""

    book: str
    vrefs: list[str]
    src_texts: list[str]
    shunt_clean_drafts: list[str]
    shunt_annot_drafts: list[str]
    per_verse_candidates: list[list[str]]
    per_verse_picked_words: list[list[str]]
    per_verse_blanks: list[list[str]]
    book_term_locks: dict[str, str]
    per_verse_term_locks: list[list[tuple[str, str]]]
    planning_ms: float
    book_lex_entropy: float
    blank_rate: float
    support_fit_ms: float = 0.0
    shunt_infer_ms: float = 0.0


def _build_support_surface_inventory(
    support_tgt: Sequence[str],
) -> tuple[collections.Counter[str], dict[str, list[str]], dict[str, str]]:
    """Return (surface_word_counts, lower -> [cased_forms...], lower -> top_cased)."""
    word_counts: collections.Counter[str] = collections.Counter()
    lower_forms: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for text in support_tgt:
        for w in _surface_words(text):
            word_counts[w] += 1
            lower_forms[w.lower()][w] += 1

    lower_to_all: dict[str, list[str]] = {}
    lower_to_top: dict[str, str] = {}
    for lw, cnt in lower_forms.items():
        ordered = [w for w, _ in cnt.most_common()]
        lower_to_all[lw] = ordered
        lower_to_top[lw] = ordered[0]
    return word_counts, lower_to_all, lower_to_top


def _clean_sfl_token(tok: str) -> str:
    """Strip SFL structural prefixes/markers so standalone stems map cleanly if attested."""
    t = tok.strip()
    for ch in ("◈", "◊", "~", "+", "‧"):
        t = t.replace(ch, "")
    return t.strip()


def _map_to_attested_surfaces(
    tokens: Sequence[str],
    attested_set: set[str] | frozenset[str],
    lower_to_all: dict[str, list[str]],
    max_variants_per_lower: int = 2,
) -> list[str]:
    """Map raw/SFL tokens onto attested support surface forms in insertion order."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in tokens:
        if not raw:
            continue
        cleaned = _clean_sfl_token(raw)
        for cand in (raw, cleaned):
            if not cand:
                continue
            if cand in attested_set and cand not in seen:
                seen.add(cand)
                out.append(cand)
            lc = cand.lower()
            for variant in lower_to_all.get(lc, ())[:max_variants_per_lower]:
                if variant not in seen:
                    seen.add(variant)
                    out.append(variant)
    return out


class ShuntHybridPlanner:
    """Runs Stack B once per book to guide and prune Stack A's constrained search."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        *,
        device: Optional[str] = None,
        tok_mode: str = "sfl_skippheme",
        em_iters: int = 5,
        top_k_ibm: int = 24,
        num_rounds: int = 6,
        blank_thresh: float = 0.55,
        ablate_register: bool = True,
        ablate_rel_bias: bool = True,
        support_cache_dir: Optional[str] = None,
    ) -> None:
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path
        self.tok_mode = tok_mode
        self.em_iters = em_iters
        self.top_k_ibm = top_k_ibm
        self.num_rounds = num_rounds
        self.blank_thresh = blank_thresh
        self.ablate_register = ablate_register
        self.ablate_rel_bias = ablate_rel_bias
        self.support_cache_dir = Path(support_cache_dir) if support_cache_dir else None

        self.model = None
        if checkpoint_path is not None:
            from shunt_diffusion.stage2_infer import load_stage2_model

            self.model = load_stage2_model(checkpoint_path, self.device)

    def _support_cache_path(
        self, support_src: Sequence[str], support_tgt: Sequence[str]
    ) -> Optional[Path]:
        if self.support_cache_dir is None:
            return None
        h = hashlib.sha256()
        h.update(f"{self.tok_mode}|{self.em_iters}|{self.top_k_ibm}|{len(support_src)}|".encode("utf-8"))
        for seq in (support_src[:50], support_tgt[:50], support_src[-50:], support_tgt[-50:]):
            for ln in seq:
                h.update(ln.encode("utf-8", errors="ignore"))
                h.update(b"\n")
        self.support_cache_dir.mkdir(parents=True, exist_ok=True)
        return self.support_cache_dir / f"support_{h.hexdigest()[:16]}.pkl"

    def plan_book(
        self,
        *,
        book: str,
        vrefs: Sequence[str],
        src_texts: Sequence[str],
        support_src: Sequence[str],
        support_tgt: Sequence[str],
    ) -> tuple[ShuntBookPlan, SupportModel]:
        """Run Stack B diffusion planner with ``use_gold_lengths=False`` (zero leakage)."""
        t0 = time.perf_counter()

        cache_path = self._support_cache_path(support_src, support_tgt)
        loaded_from_cache = False
        if cache_path is not None and cache_path.exists():
            try:
                with cache_path.open("rb") as f:
                    cached_obj = pickle.load(f)
                support, word_counts, lower_to_all, lower_to_top = cached_obj
                loaded_from_cache = True
            except Exception:
                loaded_from_cache = False

        if not loaded_from_cache:
            s_tok = SFLTokenizer.fit(list(support_src), mode=self.tok_mode)
            t_tok = SFLTokenizer.fit(list(support_tgt), mode=self.tok_mode)
            support = SupportModel(
                list(support_src),
                list(support_tgt),
                em_iters=self.em_iters,
                top_k_ibm=self.top_k_ibm,
                src_tokenizer=s_tok,
                tgt_tokenizer=t_tok,
            )
            word_counts, lower_to_all, lower_to_top = _build_support_surface_inventory(support_tgt)
            if cache_path is not None:
                try:
                    with cache_path.open("wb") as f:
                        pickle.dump((support, word_counts, lower_to_all, lower_to_top), f)
                except Exception:
                    pass

        support_fit_ms = (time.perf_counter() - t0) * 1000.0
        t_inf0 = time.perf_counter()

        # Zero gold target leakage: pass dummy target lines and use_gold_lengths=False.
        dummy_tgts = [""] * len(src_texts)
        episode = build_book_episode(
            support=support,
            book=book,
            vrefs=list(vrefs),
            src_texts=list(src_texts),
            tgt_texts=dummy_tgts,
            use_gold_lengths=False,
            max_slots=52,
        )

        from shunt_diffusion.metrics import compute_book_lexical_entropy

        if self.model is not None:
            from shunt_diffusion.stage2_infer import decode_neural_shunt

            result = decode_neural_shunt(
                self.model,
                support,
                episode,
                device=self.device,
                num_rounds=self.num_rounds,
                blank_thresh=self.blank_thresh,
                ablate_register=self.ablate_register,
                ablate_rel_bias=self.ablate_rel_bias,
            )
        else:
            from shunt_diffusion.stage1_nonneural import decode_shunt_nonneural

            result = decode_shunt_nonneural(
                support,
                episode,
                num_rounds=self.num_rounds,
            )

        clean_drafts, annot_drafts = render_book_drafts(episode, result.state)
        book_lex_ent = compute_book_lexical_entropy(episode, result.state)

        attested_set = set(word_counts.keys())

        v_count = len(src_texts)
        per_verse_picked: list[list[str]] = []
        per_verse_cands: list[list[str]] = []
        per_verse_blanks: list[list[str]] = []
        total_slots = 0
        blank_slots = 0

        # Track recurring source -> chosen target word counts for book_term_locks
        src_tgt_votes: dict[str, collections.Counter[str]] = collections.defaultdict(
            collections.Counter
        )

        for v in range(v_count):
            l_v = int(episode.slot_lengths[v])
            total_slots += l_v

            draft_words_raw = _surface_words(clean_drafts[v])
            picked = _map_to_attested_surfaces(
                draft_words_raw, attested_set, lower_to_all, max_variants_per_lower=1
            )
            per_verse_picked.append(picked)

            blanks_v = _BLANK_RE.findall(annot_drafts[v])
            per_verse_blanks.append(list(dict.fromkeys(blanks_v)))

            # Collect rich lexical pool: picked words + candidate pool + top IBM1 translations
            ibm_words: list[str] = []
            for sw in episode.src_tokens[v]:
                for tw, p_st in sorted(
                    support.t_s2t.get(sw, {}).items(), key=lambda kv: -kv[1]
                )[:12]:
                    if p_st > 0.01:
                        ibm_words.append(tw)

            cands_raw = list(picked) + [w for w in episode.cand_display[v] if w] + ibm_words
            mapped_cands = _map_to_attested_surfaces(
                cands_raw, attested_set, lower_to_all, max_variants_per_lower=2
            )
            per_verse_cands.append(mapped_cands)

            # Vote on book-level term locks from non-blank aligned slots
            for j in range(l_v):
                idx = int(result.state[v, j])
                sw = episode.slot_src_tok[v][j]
                if idx < 0 or idx >= len(episode.cand_display[v]) or not episode.cand_display[v][idx]:
                    blank_slots += 1
                    continue
                if not sw or sw not in episode.recurring_src_words:
                    continue
                chosen_tok = episode.cand_pool[v][idx]
                mapped = _map_to_attested_surfaces(
                    [chosen_tok, episode.cand_display[v][idx]],
                    attested_set,
                    lower_to_all,
                    max_variants_per_lower=1,
                )
                if mapped:
                    src_tgt_votes[sw][mapped[0]] += 1

        book_term_locks: dict[str, str] = {}
        for sw, cnt in src_tgt_votes.items():
            best_tw, freq = cnt.most_common(1)[0]
            if freq >= 2:
                book_term_locks[sw] = best_tw

        per_verse_term_locks: list[list[tuple[str, str]]] = []
        for v in range(v_count):
            locks_v: list[tuple[str, str]] = []
            seen_sw: set[str] = set()
            for sw in episode.src_tokens[v]:
                if sw in book_term_locks and sw not in seen_sw:
                    seen_sw.add(sw)
                    locks_v.append((sw, book_term_locks[sw]))
            per_verse_term_locks.append(locks_v)

        t_end = time.perf_counter()
        planning_ms = (t_end - t0) * 1000.0
        shunt_infer_ms = (t_end - t_inf0) * 1000.0
        plan = ShuntBookPlan(
            book=book,
            vrefs=list(vrefs),
            src_texts=list(src_texts),
            shunt_clean_drafts=clean_drafts,
            shunt_annot_drafts=annot_drafts,
            per_verse_candidates=per_verse_cands,
            per_verse_picked_words=per_verse_picked,
            per_verse_blanks=per_verse_blanks,
            book_term_locks=book_term_locks,
            per_verse_term_locks=per_verse_term_locks,
            planning_ms=planning_ms,
            book_lex_entropy=float(book_lex_ent),
            blank_rate=(blank_slots / max(1, total_slots)),
            support_fit_ms=support_fit_ms,
            shunt_infer_ms=shunt_infer_ms,
        )
        return plan, support


@dataclass
class ShuntPrunedBase:
    """Reusable language-level tables for constructing per-verse pruned Stack A indices."""

    word_counts: collections.Counter[str]
    punct_counts: collections.Counter[str]
    zipf_core_words: list[str]
    require_spaces: bool
    eos_token_ids: frozenset[int]
    base_corpus_ngrams: dict[tuple[str, ...], list[MacroCandidate]]
    base_corpus_start_ngrams: dict[int, list[MacroCandidate]]
    base_skip_triggers: dict[str, list[MacroCandidate]]

    @classmethod
    def from_support(
        cls,
        support_tgt: Sequence[str],
        tokenizer: Any,
        *,
        zipf_core_k: int = 200,
        base_index: Optional[MacroUnitIndex] = None,
        extra_stop_ids: Sequence[int] = (),
    ) -> "ShuntPrunedBase":
        word_counts: collections.Counter[str] = collections.Counter()
        punct_counts: collections.Counter[str] = collections.Counter()
        for text in support_tgt:
            if not text:
                continue
            for raw in text.split():
                nfkc = unicodedata.normalize("NFKC", raw)
                for sub in _split_punctuation(nfkc):
                    if not sub:
                        continue
                    if all(
                        ch.isspace()
                        or unicodedata.category(ch).startswith("P")
                        or unicodedata.category(ch).startswith("S")
                        for ch in sub
                    ):
                        punct_counts[sub] += 1
                    else:
                        word_counts[sub] += 1

        zipf_core_words = [w for w, _ in word_counts.most_common(zipf_core_k)]
        req_sp = base_index.require_spaces if base_index is not None else _infer_require_spaces(support_tgt)

        eos_ids: set[int] = set(int(x) for x in extra_stop_ids)
        if base_index is not None:
            eos_ids.update(base_index.eos_token_ids)
        if getattr(tokenizer, "eos_token_id", None) is not None:
            eos_ids.add(int(tokenizer.eos_token_id))
        for nl in ("\n", "\r\n"):
            nl_ids = _encode_clean(tokenizer, nl)
            if len(nl_ids) == 1:
                eos_ids.add(nl_ids[0])

        return cls(
            word_counts=word_counts,
            punct_counts=punct_counts,
            zipf_core_words=zipf_core_words,
            require_spaces=req_sp,
            eos_token_ids=frozenset(eos_ids),
            base_corpus_ngrams=base_index.corpus_ngrams if base_index is not None else {},
            base_corpus_start_ngrams=base_index.corpus_start_ngrams if base_index is not None else {},
            base_skip_triggers=base_index.skip_triggers if base_index is not None else {},
        )


def build_shunt_pruned_macro_index(
    *,
    plan: ShuntBookPlan,
    verse_idx: int,
    pruned_base: ShuntPrunedBase,
    retrieved_target_texts: Sequence[str],
    tokenizer: Any,
    allow_epistemic_blanks: bool = False,
) -> MacroUnitIndex:
    """Build a compact per-verse ``MacroUnitIndex`` pruned by Stack B's plan."""
    allowed_words: list[str] = []
    seen: set[str] = set()

    def _add_word(w: str) -> None:
        if w and w not in seen:
            seen.add(w)
            allowed_words.append(w)

    # 1. Book term locks (highest lexical priority)
    for _, tw in plan.per_verse_term_locks[verse_idx]:
        _add_word(tw)
    # 2. Stack B picked surface words + top-48 shunted candidates
    for w in plan.per_verse_picked_words[verse_idx]:
        _add_word(w)
    for w in plan.per_verse_candidates[verse_idx]:
        _add_word(w)
    # 3. Retrieved 10-shot example words
    for ex_t in retrieved_target_texts:
        for w in _surface_words(ex_t):
            _add_word(w)
    # 4. Zipf-core closed-class / glue vocabulary
    for w in pruned_base.zipf_core_words:
        _add_word(w)

    req_sp = pruned_base.require_spaces
    trie_any = TokenTrie()
    trie_after_word = TokenTrie()

    for w in allowed_words:
        freq = max(1, pruned_base.word_counts.get(w, 1))
        bare_ids = _encode_clean(tokenizer, w)
        if bare_ids:
            trie_any.insert(bare_ids, ends_with_space=False, freq=freq, surface=w)
            if not req_sp:
                trie_after_word.insert(bare_ids, ends_with_space=False, freq=freq, surface=w)
        sp_ids = _encode_clean(tokenizer, " " + w)
        if sp_ids:
            trie_any.insert(sp_ids, ends_with_space=False, freq=freq, surface=w)
            trie_after_word.insert(sp_ids, ends_with_space=False, freq=freq, surface=w)

    for p, p_freq in pruned_base.punct_counts.most_common(16):
        p_ids = _encode_clean(tokenizer, p)
        if p_ids:
            trie_any.insert(p_ids, ends_with_space=False, freq=p_freq, surface=p)
            trie_after_word.insert(p_ids, ends_with_space=False, freq=p_freq, surface=p)

    # Leading space glue token (if single token) so space + word works cleanly.
    sp_only = _encode_clean(tokenizer, " ")
    if len(sp_only) == 1:
        trie_any.insert(sp_only, ends_with_space=True, freq=1, surface=" ")
        trie_after_word.insert(sp_only, ends_with_space=True, freq=1, surface=" ")

    if allow_epistemic_blanks:
        for blank_lit in plan.per_verse_blanks[verse_idx]:
            b_ids = _encode_clean(tokenizer, blank_lit)
            if b_ids:
                trie_any.insert(b_ids, ends_with_space=False, freq=5, surface=blank_lit)
            sb_ids = _encode_clean(tokenizer, " " + blank_lit)
            if sb_ids:
                trie_any.insert(sb_ids, ends_with_space=False, freq=5, surface=blank_lit)
                trie_after_word.insert(sb_ids, ends_with_space=False, freq=5, surface=blank_lit)

    trie_any.finalize()
    trie_after_word.finalize()

    # Build priority macro drafts for Stack B term locks & slot picks.
    sep = " " if req_sp else ""
    prio: list[MacroCandidate] = []
    seen_prio: set[tuple[int, ...]] = set()
    for _, tw in plan.per_verse_term_locks[verse_idx]:
        for form in (sep + tw, tw):
            tids = _encode_clean(tokenizer, form)
            if len(tids) >= 2 and tids not in seen_prio:
                seen_prio.add(tids)
                prio.append(
                    MacroCandidate(
                        token_ids=tids,
                        surface=tw,
                        kind="shunt_term_lock",
                        priority=250.0,
                    )
                )
    for pw in plan.per_verse_picked_words[verse_idx]:
        for form in (sep + pw, pw):
            tids = _encode_clean(tokenizer, form)
            if len(tids) >= 2 and tids not in seen_prio:
                seen_prio.add(tids)
                prio.append(
                    MacroCandidate(
                        token_ids=tids,
                        surface=pw,
                        kind="shunt_pick",
                        priority=180.0,
                    )
                )

    base_pruned = MacroUnitIndex(
        trie_any=trie_any,
        trie_after_word=trie_after_word,
        attested_vocab=frozenset(allowed_words),
        require_spaces=req_sp,
        eos_token_ids=pruned_base.eos_token_ids,
        example_ngrams={},
        corpus_ngrams=pruned_base.base_corpus_ngrams,
        example_start_ngrams={},
        corpus_start_ngrams=pruned_base.base_corpus_start_ngrams,
        skip_triggers=pruned_base.base_skip_triggers,
        priority_macros=tuple(prio),
    )
    return base_pruned.with_retrieved_examples(retrieved_target_texts, tokenizer)


def compute_script_bpe_fertility(
    support_tgt: Sequence[str],
    tokenizer: Any,
    *,
    max_lines: int = 400,
) -> float:
    """Measure BPE tokens per surface word strictly on ``support_tgt`` (zero leakage)."""
    total_toks = 0
    total_words = 0
    for line in list(support_tgt)[:max_lines]:
        words = _surface_words(line)
        if not words:
            continue
        total_words += len(words)
        total_toks += len(_encode_clean(tokenizer, line))
    if total_words <= 0:
        return 1.0
    return float(total_toks) / float(total_words)


def select_adaptive_hybrid_mode(
    script_bpe_fertility: float,
    model_num_params: int,
) -> str:
    """Choose between clean pruned ``H1`` and full ``H2`` with zero leakage (Iter 5).

    Iter 4 showed that ``H2_lite`` (glossary-only prompt without draft vocabulary)
    consistently hurt quality relative to clean ``H1`` (pruned trie + priority macros,
    zero prompt clutter). Therefore the Iter 5 router selects:
    - ``H1`` for high-resource / natively tokenized scripts (fertility <= 1.8) or
      stronger models (> 2.5B params) so native fluency and word order are preserved.
    - ``H2`` for small models (<= 2.5B params) on fragmented scripts (fertility > 1.8)
      that benefit from full Stack B ``[Book glossary]`` + ``[Draft vocabulary]``.
    """
    if script_bpe_fertility <= 1.8 or model_num_params > 2_500_000_000:
        return "H1"
    return "H2"


def format_shunt_guided_prompt(
    base_prompt: str,
    plan: ShuntBookPlan,
    verse_idx: int,
    *,
    max_glossary: int = 10,
    max_draft_words: int = 18,
    include_draft_vocab: bool = True,
    include_epistemic_blanks: bool = False,
) -> str:
    """Inject Stack B's book glossary & optional draft/blank hints before ``[Translation]:``."""
    locks = plan.per_verse_term_locks[verse_idx][:max_glossary]
    draft_words = plan.per_verse_picked_words[verse_idx][:max_draft_words] if include_draft_vocab else []
    blanks = plan.per_verse_blanks[verse_idx][:6] if include_epistemic_blanks else []

    lines: list[str] = []
    if locks:
        gloss = ", ".join(f"{sw}={tw}" for sw, tw in locks)
        lines.append(f"[Book glossary]: {gloss}")
    if draft_words:
        lines.append(f"[Draft vocabulary]: {' '.join(draft_words)}")
    if blanks:
        lines.append(f"[Unknown concepts (keep marker if needed)]: {', '.join(blanks)}")

    if not lines:
        return base_prompt

    hint_block = "\n".join(lines)
    if "[Translation]:" in base_prompt:
        head, tail = base_prompt.rsplit("[Translation]:", 1)
        return f"{head.rstrip()}\n{hint_block}\n[Translation]:{tail}"
    return f"{base_prompt.rstrip()}\n{hint_block}\n"


def compute_surface_epistemic_metrics(
    src_texts: Sequence[str],
    hyp_texts: Sequence[str],
    ref_texts: Sequence[str],
    support: SupportModel,
    *,
    support_surface_vocab: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Evaluate emitted ``[___:<concept>]`` blanks against genuine unseen OOV concepts."""
    sup_lower = (
        {w.lower() for w in support_surface_vocab}
        if support_surface_vocab is not None
        else {w.lower() for w in support.tgt_vocab}
    )

    tp = 0
    fp = 0
    fn = 0
    blank_verses = 0
    total_blanks = 0
    clean_hyps: list[str] = []

    for s_txt, h_txt, r_txt in zip(src_texts, hyp_texts, ref_texts):
        raw_h = h_txt or ""
        blanks_found = _BLANK_RE.findall(raw_h)
        clean_h = _BLANK_RE.sub(" ", raw_h).strip()
        clean_h = " ".join(clean_h.split())
        clean_hyps.append(clean_h)

        ref_words = _surface_words(r_txt)
        has_gold_oov = any(w.lower() not in sup_lower for w in ref_words)
        src_toks_low = set(tokenize(s_txt, lowercase=True))
        rare_src = {
            sw
            for sw in src_toks_low
            if support.src_support_count.get(sw, 0) <= 1
            or max(support.t_s2t.get(sw, {}).values(), default=0.0) < 0.08
        }
        true_gap = has_gold_oov or bool(rare_src)

        if blanks_found:
            blank_verses += 1
            total_blanks += len(blanks_found)
            for b in blanks_found:
                concept = b[5:-1].strip().lower()
                if concept in rare_src or has_gold_oov:
                    tp += 1
                else:
                    fp += 1
        elif true_gap:
            fn += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    n = max(1, len(hyp_texts))
    return {
        "blank_verse_pct": round(100.0 * blank_verses / n, 2),
        "total_blanks_emitted": int(total_blanks),
        "oov_blank_precision": round(prec, 4),
        "oov_blank_recall": round(rec, 4),
        "oov_blank_f1": round(f1, 4),
        "clean_hyp_texts": clean_hyps,
    }


def compute_surface_term_consistency(
    src_texts: Sequence[str],
    hyp_texts: Sequence[str],
    support: SupportModel,
    *,
    min_verses: int = 2,
) -> float:
    """Book-level terminology consistency in [0, 1] comparable across Stack A & Stack B.

    Identifies recurring source content words across ``src_texts`` (df >= ``min_verses``
    and IDF >= 35th percentile), then for each occurrence finds the aligned token in the
    hypothesis with highest ``support.t_s2t[sw][tw]`` (> 0.05) and computes the
    dominant translation share ``max_count / total_aligned_verses`` averaged over terms.
    """
    s_tok = getattr(support, "src_tokenizer", None)
    t_tok = getattr(support, "tgt_tokenizer", None)
    src_toks = [
        s_tok.encode(s) if s_tok is not None else tokenize(s, lowercase=True)
        for s in src_texts
    ]
    hyp_toks = [
        t_tok.encode(h) if t_tok is not None else tokenize(h, lowercase=True)
        for h in hyp_texts
    ]

    df: collections.Counter[str] = collections.Counter()
    idf_vals: list[float] = []
    for toks in src_toks:
        for sw in set(toks):
            df[sw] += 1
        for sw in toks:
            idf_vals.append(support.src_idf.get(sw, support.default_src_idf))

    if not idf_vals:
        return 0.0
    import numpy as np

    idf_thresh = float(np.percentile(idf_vals, 35))
    recurring = {
        sw
        for sw, cnt in df.items()
        if cnt >= min_verses and support.src_idf.get(sw, support.default_src_idf) >= idf_thresh
    }
    if not recurring:
        return 0.0

    term_renders: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    term_verses: dict[str, int] = collections.defaultdict(int)

    for v, (st, ht) in enumerate(zip(src_toks, hyp_toks)):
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
                term_renders[sw][best_tw] += 1
                term_verses[sw] += 1

    scores: list[float] = []
    for sw, cnt in term_renders.items():
        tot = sum(cnt.values())
        if tot < min_verses:
            continue
        top_cnt = cnt.most_common(1)[0][1]
        scores.append(top_cnt / float(tot))
    return float(sum(scores) / len(scores)) if scores else 0.0
