"""constrained_translation.macro_speculator — Macro-token, N-gram, and Skip-gram
Speculative Decoder for low-resource constrained translation.

Implements five decoding modes sharing the same KV/recurrent cache prefill:
  - ``M0`` (``unconstrained``): Standard token-by-token greedy decoding.
  - ``M1`` (``trie_token``): Token-by-token constrained greedy via ``TokenTrie``.
  - ``M2`` (``trie_fast_forward``): Lossless multi-token jump across deterministic
    ``forced_chain`` trie spans in a single forward pass (identical output to M1).
  - ``M3a`` (``macro_spec_lossless``): Proposes candidate macro-units (triggered
    skip-grams, retrieved-example n-grams, corpus n-grams, or complete words),
    verifies in 1 pass, and accepts every constrained-argmax-matching prefix
    (mathematically identical output to M1, 0% example overfitting).
  - ``M3b`` (``macro_beam_prob``): Batched joint-probability verification over up
    to M candidate complete macro-units (complete words, retrieved n-grams, and
    triggered skip-grams), scoring by length-normalized joint log-probability
    ``sum(log P) / (L ** alpha)`` with a per-token anti-overfitting floor.

All index/trie construction is pure Python and offline-testable with any
tokenizer exposing ``encode(str, add_special_tokens=False)`` and ``decode(ids)``.
"""

from __future__ import annotations

import collections
import copy
import math
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

from constrained_translation.grammar_builder import _infer_require_spaces
from constrained_translation.vocab_extractor import _split_punctuation


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MacroCandidate:
    """A multi-token unit (complete word, n-gram, or skip-gram completion)."""

    token_ids: tuple[int, ...]
    surface: str
    kind: str       # "word" | "example_ngram" | "corpus_ngram" | "skipgram" | "forced_chain"
    priority: float


@dataclass
class TrieNode:
    """Node inside ``TokenTrie``."""

    node_id: int
    children: dict[int, int] = field(default_factory=dict)
    is_end: bool = False
    ends_with_space: bool = False
    word_freq: int = 0
    forced_chain: tuple[int, ...] = ()
    best_completion: tuple[int, ...] = ()
    best_completion_surface: str = ""
    word_completions: list[MacroCandidate] = field(default_factory=list)


@dataclass
class MacroDecodeResult:
    """Result + telemetry from a single verse decode."""

    mode: str
    text: str
    token_ids: list[int]
    forward_passes: int
    tokens_generated: int
    tokens_per_pass: float
    latency_ms: float
    macro_accepts_by_type: dict[str, int]
    oov_word_rate: float
    max_example_char4_jaccard: float


# ---------------------------------------------------------------------------
# Helpers: tokenization, char-4gram Jaccard, cache cloning
# ---------------------------------------------------------------------------


def _surface_words(text: str) -> list[str]:
    """Extract NFKC non-punctuation surface words from *text*."""
    out: list[str] = []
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
                continue
            out.append(sub)
    return out


def char_4gram_jaccard(a: str, b: str) -> float:
    """Compute character 4-gram Jaccard similarity between two strings."""
    na = unicodedata.normalize("NFKC", a).strip()
    nb = unicodedata.normalize("NFKC", b).strip()
    if len(na) < 4 or len(nb) < 4:
        return 1.0 if na and na == nb else 0.0
    ga = {na[i : i + 4] for i in range(len(na) - 3)}
    gb = {nb[i : i + 4] for i in range(len(nb) - 3)}
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def _encode_clean(tokenizer: Any, text: str) -> tuple[int, ...]:
    """Encode *text* without special tokens."""
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    return tuple(int(t) for t in ids)


def _decode_clean(tokenizer: Any, token_ids: Sequence[int]) -> str:
    """Decode *token_ids* cleanly."""
    try:
        return str(tokenizer.decode(list(token_ids), skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(list(token_ids)))


def _clone_cache(cache: Any, batch_repeat: int = 1) -> Any:
    """Deep-clone a HuggingFace DynamicCache (including LinearAttentionLayer states)."""
    if cache is None:
        return None
    if not hasattr(cache, "layers"):
        cloned = copy.deepcopy(cache)
        if batch_repeat > 1 and hasattr(cloned, "batch_repeat_interleave"):
            cloned.batch_repeat_interleave(batch_repeat)
        return cloned

    import torch

    def _clone_obj(val: Any) -> Any:
        if isinstance(val, torch.Tensor):
            t = val.clone()
            if batch_repeat > 1:
                t = t.repeat_interleave(batch_repeat, dim=0)
            return t
        if isinstance(val, dict):
            return {k: _clone_obj(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_clone_obj(v) for v in val]
        if isinstance(val, tuple):
            return tuple(_clone_obj(v) for v in val)
        return copy.copy(val)

    new_cache = copy.copy(cache)
    new_layers = []
    for layer in cache.layers:
        nl = copy.copy(layer)
        for attr in ("keys", "values", "conv_states", "recurrent_states"):
            if hasattr(layer, attr):
                setattr(nl, attr, _clone_obj(getattr(layer, attr)))
        for attr in ("is_conv_states_initialized", "is_recurrent_states_initialized", "conv_kernel_size"):
            if hasattr(layer, attr):
                v = getattr(layer, attr)
                if isinstance(v, dict):
                    setattr(nl, attr, dict(v))
                elif isinstance(v, list):
                    setattr(nl, attr, list(v))
        new_layers.append(nl)
    new_cache.layers = new_layers
    return new_cache


def _select_cache_batch_idx(cache: Any, idx: int) -> Any:
    """Slice a batched DynamicCache down to batch index *idx* (shape [1, ...])."""
    if cache is None:
        return None
    if not hasattr(cache, "layers"):
        if hasattr(cache, "batch_select_indices"):
            cache.batch_select_indices([idx])
        return cache

    import torch

    def _slice_obj(val: Any) -> Any:
        if isinstance(val, torch.Tensor):
            return val[idx : idx + 1].contiguous()
        if isinstance(val, dict):
            return {k: _slice_obj(v) for k, v in val.items()}
        if isinstance(val, list):
            return [_slice_obj(v) for v in val]
        if isinstance(val, tuple):
            return tuple(_slice_obj(v) for v in val)
        return val

    for layer in cache.layers:
        for attr in ("keys", "values", "conv_states", "recurrent_states"):
            if hasattr(layer, attr):
                setattr(layer, attr, _slice_obj(getattr(layer, attr)))
    return cache


def _cache_has_linear_layers(cache: Any) -> bool:
    if cache is None or not hasattr(cache, "layers"):
        return False
    return any(hasattr(layer, "recurrent_states") for layer in cache.layers)


# ---------------------------------------------------------------------------
# TokenTrie & MacroUnitIndex
# ---------------------------------------------------------------------------


class TokenTrie:
    """Prefix trie over BPE token IDs for complete attested words/punctuation."""

    def __init__(self) -> None:
        self.nodes: list[TrieNode] = [TrieNode(node_id=0)]
        self._finalized = False

    def insert(
        self,
        token_ids: tuple[int, ...],
        *,
        ends_with_space: bool = False,
        freq: int = 1,
        surface: str = "",
    ) -> None:
        if not token_ids:
            return
        self._finalized = False
        cur = 0
        for tid in token_ids:
            node = self.nodes[cur]
            nxt = node.children.get(tid)
            if nxt is None:
                nxt = len(self.nodes)
                self.nodes.append(TrieNode(node_id=nxt))
                node.children[tid] = nxt
            cur = nxt
        end_node = self.nodes[cur]
        end_node.is_end = True
        if ends_with_space:
            end_node.ends_with_space = True
        end_node.word_freq = max(end_node.word_freq, freq)
        if surface and not end_node.best_completion_surface:
            end_node.best_completion_surface = surface

    def finalize(self, max_completions_per_node: int = 6) -> None:
        """Precompute forced_chain and top word completions at each node."""
        if self._finalized:
            return
        # Collect all terminal completions bottom-up.
        subtree_ends: list[list[tuple[int, tuple[int, ...], str]]] = [[] for _ in self.nodes]
        for nid in range(len(self.nodes) - 1, -1, -1):
            node = self.nodes[nid]
            collected: list[tuple[int, tuple[int, ...], str]] = []
            if node.is_end:
                collected.append((node.word_freq, (), node.best_completion_surface))
            for tid, child_id in node.children.items():
                for freq, suffix, surf in subtree_ends[child_id]:
                    collected.append((freq, (tid,) + suffix, surf))
            collected.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
            subtree_ends[nid] = collected[:max_completions_per_node]

            if nid != 0 and collected:
                best_freq, best_suf, best_surf = collected[0]
                node.best_completion = best_suf
                node.best_completion_surface = best_surf
                node.word_completions = [
                    MacroCandidate(
                        token_ids=suf,
                        surface=surf,
                        kind="word",
                        priority=float(freq),
                    )
                    for freq, suf, surf in collected[:max_completions_per_node]
                    if len(suf) >= 1
                ]

            # Precompute longest deterministic forced chain from node (for M2).
            if nid != 0 and not node.is_end and len(node.children) == 1:
                chain: list[int] = []
                probe = nid
                while not self.nodes[probe].is_end and len(self.nodes[probe].children) == 1:
                    only_tid, next_id = next(iter(self.nodes[probe].children.items()))
                    chain.append(only_tid)
                    probe = next_id
                    if len(chain) >= 16:
                        break
                node.forced_chain = tuple(chain)
            else:
                node.forced_chain = ()

        self._finalized = True

    def allowed_root_tokens(self) -> frozenset[int]:
        return frozenset(self.nodes[0].children.keys())


class MacroUnitIndex:
    """Attested complete-word tries + n-gram + skip-gram index for a language."""

    def __init__(
        self,
        *,
        trie_any: TokenTrie,
        trie_after_word: TokenTrie,
        attested_vocab: frozenset[str],
        require_spaces: bool,
        eos_token_ids: frozenset[int],
        example_ngrams: dict[tuple[str, ...], list[MacroCandidate]],
        corpus_ngrams: dict[tuple[str, ...], list[MacroCandidate]],
        example_start_ngrams: dict[int, list[MacroCandidate]],
        corpus_start_ngrams: dict[int, list[MacroCandidate]],
        skip_triggers: dict[str, list[MacroCandidate]],
        priority_macros: tuple[MacroCandidate, ...] = (),
    ) -> None:
        self.trie_any = trie_any
        self.trie_after_word = trie_after_word
        self.attested_vocab = attested_vocab
        self.require_spaces = require_spaces
        self.eos_token_ids = eos_token_ids
        self.example_ngrams = example_ngrams
        self.corpus_ngrams = corpus_ngrams
        self.example_start_ngrams = example_start_ngrams
        self.corpus_start_ngrams = corpus_start_ngrams
        self.skip_triggers = skip_triggers
        self.priority_macros = priority_macros

    @classmethod
    def build_language_base(
        cls,
        support_target_texts: Sequence[str],
        tokenizer: Any,
        *,
        max_words: int = 6000,
        max_corpus_ngrams: int = 1500,
        min_corpus_ngram_freq: int = 3,
        use_sfl_skipgrams: bool = True,
        extra_stop_ids: Iterable[int] = (),
        extra_words: Iterable[str] = (),
    ) -> "MacroUnitIndex":
        """Build language-level tries, recurring corpus n-grams, and SFL skip-grams."""
        word_counts: collections.Counter[str] = collections.Counter()
        punct_counts: collections.Counter[str] = collections.Counter()
        bigram_counts: collections.Counter[tuple[str, str]] = collections.Counter()
        trigram_counts: collections.Counter[tuple[str, str, str]] = collections.Counter()

        for text in support_target_texts:
            if not text:
                continue
            words_in_line: list[str] = []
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
                        words_in_line.append(sub)
            for i in range(len(words_in_line) - 1):
                bigram_counts[(words_in_line[i], words_in_line[i + 1])] += 1
            for i in range(len(words_in_line) - 2):
                trigram_counts[(words_in_line[i], words_in_line[i + 1], words_in_line[i + 2])] += 1

        req_sp = _infer_require_spaces(support_target_texts)
        top_words = [w for w, _ in word_counts.most_common(max_words)]
        if extra_words:
            seen_top = set(top_words)
            for ew in extra_words:
                if ew and ew not in seen_top:
                    seen_top.add(ew)
                    top_words.append(ew)
        attested_vocab = frozenset(top_words)

        trie_any = TokenTrie()
        trie_after_word = TokenTrie()

        for w in top_words:
            freq = max(1, word_counts.get(w, 1))
            bare_ids = _encode_clean(tokenizer, w)
            if bare_ids:
                trie_any.insert(bare_ids, ends_with_space=False, freq=freq, surface=w)
                if not req_sp:
                    trie_after_word.insert(bare_ids, ends_with_space=False, freq=freq, surface=w)
            sp_ids = _encode_clean(tokenizer, " " + w)
            if sp_ids:
                trie_any.insert(sp_ids, ends_with_space=False, freq=freq, surface=w)
                trie_after_word.insert(sp_ids, ends_with_space=False, freq=freq, surface=w)

        base_punct = [".", ",", "!", "?", ";", ":", "'", '"']
        all_punct = list(dict.fromkeys(base_punct + [p for p, _ in punct_counts.most_common(64)]))
        for p in all_punct:
            pf = max(1, punct_counts.get(p, 1))
            p_ids = _encode_clean(tokenizer, p)
            if p_ids:
                trie_any.insert(p_ids, ends_with_space=False, freq=pf, surface=p)
                trie_after_word.insert(p_ids, ends_with_space=False, freq=pf, surface=p)
            ps_ids = _encode_clean(tokenizer, p + " ")
            if ps_ids:
                trie_after_word.insert(ps_ids, ends_with_space=True, freq=pf, surface=p + " ")
            sp_p_ids = _encode_clean(tokenizer, " " + p)
            if sp_p_ids:
                trie_any.insert(sp_p_ids, ends_with_space=False, freq=pf, surface=p)
                trie_after_word.insert(sp_p_ids, ends_with_space=False, freq=pf, surface=p)

        trie_any.finalize()
        trie_after_word.finalize()

        # Corpus n-grams indexed by previous surface word (for contextual lookahead)
        # AND by first token ID (for word-boundary batch scoring).
        corpus_ngrams: dict[tuple[str, ...], list[MacroCandidate]] = collections.defaultdict(list)
        corpus_start_ngrams: dict[int, list[MacroCandidate]] = collections.defaultdict(list)

        merged_ngrams: list[tuple[int, tuple[str, ...]]] = []
        for ng, cnt in bigram_counts.items():
            if cnt >= min_corpus_ngram_freq:
                merged_ngrams.append((cnt, ng))
        for ng, cnt in trigram_counts.items():
            if cnt >= min_corpus_ngram_freq:
                merged_ngrams.append((cnt * 2, ng))
        merged_ngrams.sort(reverse=True)

        word_set = set(top_words)
        for score, ng in merged_ngrams[:max_corpus_ngrams]:
            if not all(w in word_set for w in ng):
                continue
            phrase = (" " if req_sp else "").join(ng)
            sp_phrase = (" " if req_sp else "") + phrase
            tids = _encode_clean(tokenizer, sp_phrase)
            if 2 <= len(tids) <= 10:
                cand = MacroCandidate(
                    token_ids=tids,
                    surface=phrase,
                    kind="corpus_ngram",
                    priority=float(score),
                )
                corpus_start_ngrams[tids[0]].append(cand)
            # Also store continuation keyed by prefix word ng[0] -> remaining words ng[1:]
            tail_phrase = (" " if req_sp else "") + (" " if req_sp else "").join(ng[1:])
            tail_ids = _encode_clean(tokenizer, tail_phrase)
            if 2 <= len(tail_ids) <= 10:
                corpus_ngrams[(ng[0],)].append(
                    MacroCandidate(
                        token_ids=tail_ids,
                        surface=" ".join(ng[1:]),
                        kind="corpus_ngram",
                        priority=float(score),
                    )
                )

        # SFL skip-grams (A ... B) fitted strictly on support_target_texts.
        skip_triggers: dict[str, list[MacroCandidate]] = collections.defaultdict(list)
        if use_sfl_skipgrams and support_target_texts:
            from shunt_diffusion.sfl_tokenizer import SFLTokenizer

            sfl = SFLTokenizer.fit(list(support_target_texts), mode="sfl_skippheme")
            # Map lowercased SFL words back to most common cased attested surface form.
            lower_to_cased: dict[str, str] = {}
            for w in top_words:
                lw = w.lower()
                if lw not in lower_to_cased:
                    lower_to_cased[lw] = w

            for wl, targets in sfl.clause_skip_fwd.items():
                cased_a = lower_to_cased.get(wl)
                if not cased_a:
                    continue
                for wr, weight in sorted(targets.items(), key=lambda kv: -kv[1])[:8]:
                    cased_b = lower_to_cased.get(wr)
                    if not cased_b or cased_b not in word_set:
                        continue
                    tids = _encode_clean(tokenizer, (" " if req_sp else "") + cased_b)
                    if len(tids) >= 2:
                        skip_triggers[cased_a].append(
                            MacroCandidate(
                                token_ids=tids,
                                surface=cased_b,
                                kind="skipgram",
                                priority=float(weight) * 10.0,
                            )
                        )

        eos_ids: set[int] = set(int(x) for x in extra_stop_ids)
        if getattr(tokenizer, "eos_token_id", None) is not None:
            eos_ids.add(int(tokenizer.eos_token_id))
        for nl in ("\n", "\r\n"):
            nl_ids = _encode_clean(tokenizer, nl)
            if len(nl_ids) == 1:
                eos_ids.add(nl_ids[0])

        return cls(
            trie_any=trie_any,
            trie_after_word=trie_after_word,
            attested_vocab=attested_vocab,
            require_spaces=req_sp,
            eos_token_ids=frozenset(eos_ids),
            example_ngrams={},
            corpus_ngrams=dict(corpus_ngrams),
            example_start_ngrams={},
            corpus_start_ngrams=dict(corpus_start_ngrams),
            skip_triggers=dict(skip_triggers),
        )

    def with_retrieved_examples(
        self,
        retrieved_target_texts: Sequence[str],
        tokenizer: Any,
    ) -> "MacroUnitIndex":
        """Return a shallow-extended copy adding verse-specific retrieved words,
        2–4 word n-grams, and skip-gram pairs (distance 2–4) from examples."""
        trie_any = self.trie_any
        trie_after_word = self.trie_after_word
        extra_words: set[str] = set()

        ex_lines_words: list[list[str]] = []
        for text in retrieved_target_texts:
            words = _surface_words(text)
            ex_lines_words.append(words)
            for w in words:
                if w not in self.attested_vocab:
                    extra_words.add(w)

        if extra_words:
            # Clone tries only when retrieved examples introduce words beyond top max_words.
            trie_any = copy.deepcopy(self.trie_any)
            trie_after_word = copy.deepcopy(self.trie_after_word)
            for w in sorted(extra_words):
                bare_ids = _encode_clean(tokenizer, w)
                if bare_ids:
                    trie_any.insert(bare_ids, ends_with_space=False, freq=5, surface=w)
                    if not self.require_spaces:
                        trie_after_word.insert(bare_ids, ends_with_space=False, freq=5, surface=w)
                sp_ids = _encode_clean(tokenizer, " " + w)
                if sp_ids:
                    trie_any.insert(sp_ids, ends_with_space=False, freq=5, surface=w)
                    trie_after_word.insert(sp_ids, ends_with_space=False, freq=5, surface=w)
            trie_any.finalize()
            trie_after_word.finalize()

        ex_ngrams: dict[tuple[str, ...], list[MacroCandidate]] = collections.defaultdict(list)
        ex_start_ngrams: dict[int, list[MacroCandidate]] = collections.defaultdict(list)
        skip_triggers: dict[str, list[MacroCandidate]] = {
            k: list(v) for k, v in self.skip_triggers.items()
        }

        sep = " " if self.require_spaces else ""
        seen_cands: set[tuple[str, tuple[int, ...]]] = set()

        for words in ex_lines_words:
            lw = len(words)
            for i in range(lw):
                # 2- to 4-word n-grams
                for n in (2, 3, 4):
                    if i + n > lw:
                        continue
                    ng = tuple(words[i : i + n])
                    phrase = sep.join(ng)
                    tids = _encode_clean(tokenizer, sep + phrase)
                    if 2 <= len(tids) <= 12 and ("start", tids) not in seen_cands:
                        seen_cands.add(("start", tids))
                        ex_start_ngrams[tids[0]].append(
                            MacroCandidate(
                                token_ids=tids,
                                surface=phrase,
                                kind="example_ngram",
                                priority=100.0 + n * 10.0,
                            )
                        )
                    # Contextual continuation keyed by ng[0]
                    tail_phrase = sep.join(ng[1:])
                    tail_ids = _encode_clean(tokenizer, sep + tail_phrase)
                    if 2 <= len(tail_ids) <= 12:
                        ex_ngrams[(ng[0],)].append(
                            MacroCandidate(
                                token_ids=tail_ids,
                                surface=tail_phrase,
                                kind="example_ngram",
                                priority=100.0 + n * 10.0,
                            )
                        )

                # Example skip-grams (w_i ... w_{i+d}) for d in {2, 3, 4}
                wa = words[i]
                for d in (2, 3, 4):
                    if i + d >= lw:
                        continue
                    wb = words[i + d]
                    if wb == wa or len(wb) < 2:
                        continue
                    b_ids = _encode_clean(tokenizer, sep + wb)
                    if len(b_ids) >= 2 and ("skip:" + wa, b_ids) not in seen_cands:
                        seen_cands.add(("skip:" + wa, b_ids))
                        skip_triggers.setdefault(wa, []).append(
                            MacroCandidate(
                                token_ids=b_ids,
                                surface=wb,
                                kind="skipgram",
                                priority=60.0 - d * 5.0,
                            )
                        )

        return MacroUnitIndex(
            trie_any=trie_any,
            trie_after_word=trie_after_word,
            attested_vocab=self.attested_vocab | frozenset(extra_words),
            require_spaces=self.require_spaces,
            eos_token_ids=self.eos_token_ids,
            example_ngrams=dict(ex_ngrams),
            corpus_ngrams=self.corpus_ngrams,
            example_start_ngrams=dict(ex_start_ngrams),
            corpus_start_ngrams=self.corpus_start_ngrams,
            skip_triggers=skip_triggers,
            priority_macros=self.priority_macros,
        )


# ---------------------------------------------------------------------------
# Trie State Machine for Token-by-Token & Macro Validation
# ---------------------------------------------------------------------------


@dataclass
class _TrieCursor:
    """Tracks position across ``trie_any`` / ``trie_after_word``."""

    active_trie: TokenTrie
    node_id: int = 0          # 0 == at word/unit boundary
    at_space_boundary: bool = True
    tokens_emitted: int = 0

    def copy(self) -> "_TrieCursor":
        return _TrieCursor(
            active_trie=self.active_trie,
            node_id=self.node_id,
            at_space_boundary=self.at_space_boundary,
            tokens_emitted=self.tokens_emitted,
        )

    def boundary_trie(self, index: MacroUnitIndex) -> TokenTrie:
        if self.at_space_boundary or not index.require_spaces:
            return index.trie_any
        return index.trie_after_word

    def allowed_tokens(self, index: MacroUnitIndex) -> set[int]:
        allowed: set[int] = set()
        if self.node_id == 0:
            bt = self.boundary_trie(index)
            allowed.update(bt.nodes[0].children.keys())
            if self.tokens_emitted > 0:
                allowed.update(index.eos_token_ids)
            return allowed

        node = self.active_trie.nodes[self.node_id]
        allowed.update(node.children.keys())
        if node.is_end:
            next_bt = index.trie_any if (node.ends_with_space or not index.require_spaces) else index.trie_after_word
            allowed.update(next_bt.nodes[0].children.keys())
            allowed.update(index.eos_token_ids)
        return allowed

    def step(self, tid: int, index: MacroUnitIndex) -> Optional["_TrieCursor"]:
        """Advance cursor by *tid*. Returns None if *tid* is illegal."""
        if tid in index.eos_token_ids:
            if self.node_id == 0 and self.tokens_emitted > 0:
                return _TrieCursor(self.active_trie, 0, True, self.tokens_emitted + 1)
            if self.node_id != 0 and self.active_trie.nodes[self.node_id].is_end:
                return _TrieCursor(self.active_trie, 0, True, self.tokens_emitted + 1)
            return None

        if self.node_id == 0:
            bt = self.boundary_trie(index)
            nxt = bt.nodes[0].children.get(tid)
            if nxt is None:
                return None
            return _TrieCursor(bt, nxt, False, self.tokens_emitted + 1)

        node = self.active_trie.nodes[self.node_id]
        nxt = node.children.get(tid)
        if nxt is not None:
            return _TrieCursor(self.active_trie, nxt, False, self.tokens_emitted + 1)

        if node.is_end:
            next_bt = index.trie_any if (node.ends_with_space or not index.require_spaces) else index.trie_after_word
            nxt2 = next_bt.nodes[0].children.get(tid)
            if nxt2 is not None:
                return _TrieCursor(next_bt, nxt2, False, self.tokens_emitted + 1)

        return None

    def is_valid_sequence(self, tids: Sequence[int], index: MacroUnitIndex) -> bool:
        """Return True iff *tids* is completely valid and ends at a word boundary."""
        cur = self.copy()
        for tid in tids:
            if tid in index.eos_token_ids:
                return False
            nxt = cur.step(tid, index)
            if nxt is None:
                return False
            cur = nxt
        return cur.node_id == 0 or cur.active_trie.nodes[cur.node_id].is_end


# ---------------------------------------------------------------------------
# MacroSpeculativeDecoder
# ---------------------------------------------------------------------------


VALID_MODES = frozenset({
    "unconstrained",       # M0
    "trie_token",          # M1
    "trie_fast_forward",   # M2
    "macro_spec_lossless", # M3a
    "macro_beam_prob",     # M3b
})


class MacroSpeculativeDecoder:
    """PyTorch causal-LM decoder implementing M0, M1, M2, M3a, and M3b."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: str = "cpu",
        length_alpha: float = 1.0,
        min_token_logp: float = -6.0,
        max_candidates: int = 8,
        delta_logp_beam: float = 2.0,
        allow_ngram_beam: bool = False,
        repeat_macro_penalty: float = 1.5,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.length_alpha = length_alpha
        self.min_token_logp = min_token_logp
        self.max_candidates = max_candidates
        self.delta_logp_beam = delta_logp_beam
        self.allow_ngram_beam = allow_ngram_beam
        self.repeat_macro_penalty = repeat_macro_penalty

    def _repetition_penalty_for_surface(
        self,
        surface: str,
        recent_surfaces: Sequence[str],
    ) -> float:
        """Penalty against repeating consecutive or very recent macro surfaces."""
        if self.repeat_macro_penalty <= 0.0:
            return 0.0
        surf = surface.strip()
        if not surf or not recent_surfaces:
            return 0.0
        if len(recent_surfaces) >= 2 and recent_surfaces[-1] == surf and recent_surfaces[-2] == surf:
            return 2.5 * self.repeat_macro_penalty
        if recent_surfaces[-1] == surf:
            return self.repeat_macro_penalty
        if surf in recent_surfaces[-3:]:
            return 0.4 * self.repeat_macro_penalty
        return 0.0

    def decode(
        self,
        prompt: str,
        index: MacroUnitIndex,
        *,
        mode: str = "macro_beam_prob",
        max_tokens: int = 128,
        retrieved_target_texts: Sequence[str] = (),
    ) -> MacroDecodeResult:
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(VALID_MODES)}")

        import torch
        import torch.nn.functional as F

        t0 = time.monotonic()
        prompt_ids = _encode_clean(self.tokenizer, prompt)
        input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)

        forward_passes = 0
        accepts: dict[str, int] = collections.Counter()

        with torch.no_grad():
            import inspect

            prefill_kw: dict[str, Any] = {"input_ids": input_ids, "use_cache": True}
            try:
                if "logits_to_keep" in inspect.signature(self.model.forward).parameters:
                    prefill_kw["logits_to_keep"] = 1
            except Exception:
                pass
            out = self.model(**prefill_kw)
            forward_passes += 1
            cache = out.past_key_values
            next_logits = out.logits[0, -1, :].clone()
            del out

            generated: list[int] = []
            cursor = _TrieCursor(active_trie=index.trie_any, node_id=0, at_space_boundary=True, tokens_emitted=0)
            emitted_words_recent: list[str] = []
            recent_surfaces: list[str] = []

            def _refresh_recent_words() -> None:
                nonlocal emitted_words_recent
                txt = _decode_clean(self.tokenizer, generated)
                emitted_words_recent = _surface_words(txt)[-6:]

            def _advance_single(tokens: Sequence[int]) -> torch.Tensor:
                nonlocal cache, forward_passes
                inp = torch.tensor([list(tokens)], dtype=torch.long, device=self.device)
                step_out = self.model(input_ids=inp, cache=cache, use_cache=True) if _accepts_cache_kw(self.model) else self.model(input_ids=inp, past_key_values=cache, use_cache=True)
                forward_passes += 1
                cache = step_out.past_key_values
                return step_out.logits[0, -1, :]

            while len(generated) < max_tokens:
                if mode == "unconstrained":
                    tid = int(torch.argmax(next_logits).item())
                    if tid in index.eos_token_ids:
                        break
                    generated.append(tid)
                    accepts["token"] += 1
                    if len(generated) >= max_tokens:
                        break
                    next_logits = _advance_single([tid])
                    continue

                allowed = cursor.allowed_tokens(index)
                if not allowed:
                    break

                best_tid = _masked_argmax(next_logits, allowed)

                # Stop immediately if constrained argmax is EOS/newline.
                if best_tid in index.eos_token_ids:
                    break

                # ── M1: token-by-token constrained greedy ────────────────
                if mode == "trie_token":
                    nxt_cursor = cursor.step(best_tid, index)
                    if nxt_cursor is None:
                        break
                    generated.append(best_tid)
                    cursor = nxt_cursor
                    accepts["token"] += 1
                    if len(generated) >= max_tokens:
                        break
                    next_logits = _advance_single([best_tid])
                    continue

                # ── M2: lossless forced-chain fast-forward ───────────────
                if mode == "trie_fast_forward":
                    nxt_cursor = cursor.step(best_tid, index)
                    if nxt_cursor is None:
                        break
                    chain = nxt_cursor.active_trie.nodes[nxt_cursor.node_id].forced_chain
                    rem = max_tokens - len(generated) - 1
                    step_toks = [best_tid]
                    if chain and rem > 0:
                        for ct in chain[:rem]:
                            c_nxt = nxt_cursor.step(ct, index)
                            if c_nxt is None:
                                break
                            step_toks.append(ct)
                            nxt_cursor = c_nxt
                    generated.extend(step_toks)
                    cursor = nxt_cursor
                    if len(step_toks) > 1:
                        accepts["forced_chain"] += 1
                    else:
                        accepts["token"] += 1
                    if len(generated) >= max_tokens:
                        break
                    next_logits = _advance_single(step_toks)
                    continue

                # ── M3a: lossless macro speculative verification ─────────
                if mode == "macro_spec_lossless":
                    _refresh_recent_words()
                    draft, draft_kind = self._pick_lossless_draft(
                        best_tid=best_tid,
                        cursor=cursor,
                        index=index,
                        recent_words=emitted_words_recent,
                        max_len=min(10, max_tokens - len(generated)),
                    )
                    if len(draft) <= 1:
                        nxt_cursor = cursor.step(best_tid, index)
                        if nxt_cursor is None:
                            break
                        generated.append(best_tid)
                        cursor = nxt_cursor
                        accepts["token"] += 1
                        if len(generated) >= max_tokens:
                            break
                        next_logits = _advance_single([best_tid])
                        continue

                    # Verify draft on a cloned cache so linear-attention states are untouched.
                    v_cache = _clone_cache(cache, batch_repeat=1)
                    v_inp = torch.tensor([list(draft)], dtype=torch.long, device=self.device)
                    v_out = (
                        self.model(input_ids=v_inp, cache=v_cache, use_cache=True)
                        if _accepts_cache_kw(self.model)
                        else self.model(input_ids=v_inp, past_key_values=v_cache, use_cache=True)
                    )
                    forward_passes += 1

                    # First token draft[0] is already known to be constrained argmax `best_tid`.
                    accepted_toks: list[int] = [draft[0]]
                    cur_probe = cursor.step(draft[0], index)
                    assert cur_probe is not None

                    all_matched = True
                    next_correction: Optional[int] = None
                    stop_after_accept = False

                    for j in range(len(draft) - 1):
                        step_logits = v_out.logits[0, j, :]
                        step_allowed = cur_probe.allowed_tokens(index)
                        if not step_allowed:
                            all_matched = False
                            break
                        pred_next = _masked_argmax(step_logits, step_allowed)
                        if pred_next == draft[j + 1]:
                            nxt_p = cur_probe.step(pred_next, index)
                            if nxt_p is None:
                                all_matched = False
                                break
                            accepted_toks.append(pred_next)
                            cur_probe = nxt_p
                        else:
                            all_matched = False
                            if pred_next in index.eos_token_ids:
                                stop_after_accept = True
                            else:
                                next_correction = pred_next
                            break

                    if all_matched:
                        # All draft tokens matched! Check bonus token from final logit.
                        bonus_allowed = cur_probe.allowed_tokens(index)
                        bonus_tid = _masked_argmax(v_out.logits[0, len(draft) - 1, :], bonus_allowed) if bonus_allowed else None
                        if bonus_tid is not None and bonus_tid in index.eos_token_ids:
                            generated.extend(accepted_toks)
                            accepts[draft_kind] += 1
                            break
                        if bonus_tid is not None and len(generated) + len(accepted_toks) < max_tokens:
                            bonus_cur = cur_probe.step(bonus_tid, index)
                            if bonus_cur is not None:
                                accepted_toks.append(bonus_tid)
                                cur_probe = bonus_cur
                                generated.extend(accepted_toks)
                                cursor = cur_probe
                                accepts[draft_kind] += 1
                                if len(generated) >= max_tokens:
                                    break
                                # Advance v_cache by bonus_tid or advance cache directly.
                                cache = v_out.past_key_values
                                next_logits = _advance_single([bonus_tid])
                                continue
                        # Otherwise just commit accepted_toks and stop or reuse v_out.
                        generated.extend(accepted_toks)
                        accepts[draft_kind] += 1
                        break

                    # Partial match (plus optional correction token).
                    if next_correction is not None and len(generated) + len(accepted_toks) < max_tokens:
                        corr_cur = cur_probe.step(next_correction, index)
                        if corr_cur is not None:
                            accepted_toks.append(next_correction)
                            cur_probe = corr_cur

                    generated.extend(accepted_toks)
                    cursor = cur_probe
                    if len(accepted_toks) > 1:
                        accepts[draft_kind] += 1
                    else:
                        accepts["token"] += 1
                    if stop_after_accept or len(generated) >= max_tokens:
                        break
                    # Commit exact accepted_toks onto main cache (keeps linear-attention exact).
                    next_logits = _advance_single(accepted_toks)
                    continue

                # ── M3b: Batched Joint-Prob Macro-Unit Speculator ────────
                _refresh_recent_words()
                log_probs = F.log_softmax(next_logits.float(), dim=-1)
                lp_best = float(log_probs[best_tid].item())

                candidates = self._gather_macro_candidates(
                    log_probs=log_probs,
                    lp_best=lp_best,
                    allowed=allowed,
                    cursor=cursor,
                    index=index,
                    recent_words=emitted_words_recent,
                    max_len=min(10, max_tokens - len(generated)),
                )

                if len(candidates) <= 1 or all(len(c.token_ids) == 1 for c in candidates):
                    # Fast 1-pass resolution when all candidates are length-1 (or <=1 candidate).
                    chosen_tid = best_tid
                    chosen_surf = ""
                    chosen_kind = "token"
                    if candidates and all(len(c.token_ids) == 1 for c in candidates):
                        best_1_score = -1e18
                        for cand in candidates:
                            lp0 = float(log_probs[cand.token_ids[0]].item())
                            pen = self._repetition_penalty_for_surface(cand.surface, recent_surfaces)
                            sc = lp0 - pen
                            if sc > best_1_score:
                                best_1_score = sc
                                chosen_tid = cand.token_ids[0]
                                chosen_surf = cand.surface.strip()
                                chosen_kind = cand.kind
                    nxt_cursor = cursor.step(chosen_tid, index)
                    if nxt_cursor is None:
                        break
                    generated.append(chosen_tid)
                    cursor = nxt_cursor
                    if chosen_surf:
                        recent_surfaces = (recent_surfaces + [chosen_surf])[-4:]
                    accepts[chosen_kind] += 1
                    if len(generated) >= max_tokens:
                        break
                    next_logits = _advance_single([chosen_tid])
                    continue

                # Batched verification of all M candidates in ONE forward pass.
                max_c_len = max(len(c.token_ids) for c in candidates)
                m_batch = len(candidates)
                pad_id = int(getattr(self.tokenizer, "eos_token_id", 0) or 0)
                batch_ids = torch.full((m_batch, max_c_len), pad_id, dtype=torch.long, device=self.device)
                for b_i, cand in enumerate(candidates):
                    batch_ids[b_i, : len(cand.token_ids)] = torch.tensor(
                        list(cand.token_ids), dtype=torch.long, device=self.device
                    )

                b_cache = _clone_cache(cache, batch_repeat=m_batch)
                b_out = (
                    self.model(input_ids=batch_ids, cache=b_cache, use_cache=True)
                    if _accepts_cache_kw(self.model)
                    else self.model(input_ids=batch_ids, past_key_values=b_cache, use_cache=True)
                )
                forward_passes += 1

                best_score = -1e18
                winner_idx = -1
                for b_i, cand in enumerate(candidates):
                    toks = cand.token_ids
                    l_toks = len(toks)
                    lp0 = float(log_probs[toks[0]].item())
                    if lp0 < self.min_token_logp:
                        continue
                    total_lp = lp0
                    failed_floor = False
                    for j in range(1, l_toks):
                        step_lp = F.log_softmax(b_out.logits[b_i, j - 1, :].float(), dim=-1)
                        tok_lp = float(step_lp[toks[j]].item())
                        if tok_lp < self.min_token_logp:
                            failed_floor = True
                            break
                        total_lp += tok_lp
                    if failed_floor:
                        continue
                    rep_pen = self._repetition_penalty_for_surface(cand.surface, recent_surfaces)
                    norm_score = (total_lp / (float(l_toks) ** self.length_alpha)) - rep_pen
                    if norm_score > best_score:
                        best_score = norm_score
                        winner_idx = b_i

                if winner_idx < 0:
                    # Anti-overfitting floor rejected all multi-token candidates; take safe best_tid.
                    nxt_cursor = cursor.step(best_tid, index)
                    if nxt_cursor is None:
                        break
                    generated.append(best_tid)
                    cursor = nxt_cursor
                    accepts["token"] += 1
                    if len(generated) >= max_tokens:
                        break
                    next_logits = _advance_single([best_tid])
                    continue

                win_cand = candidates[winner_idx]
                win_toks = list(win_cand.token_ids)
                for wt in win_toks:
                    nxt_c = cursor.step(wt, index)
                    assert nxt_c is not None
                    cursor = nxt_c
                generated.extend(win_toks)
                if win_cand.surface.strip():
                    recent_surfaces = (recent_surfaces + [win_cand.surface.strip()])[-4:]
                accepts[win_cand.kind] += 1

                # Stop on triple phrase cycles (`S + S + S`) to prevent runaway repetition loops
                max_l = min(28, len(generated) // 3)
                hit_cycle = False
                for span in range(2, max_l + 1):
                    if (
                        generated[-span:] == generated[-2 * span : -span]
                        and generated[-span:] == generated[-3 * span : -2 * span]
                    ):
                        del generated[len(generated) - 2 * span :]
                        hit_cycle = True
                        break
                if hit_cycle or len(generated) >= max_tokens:
                    break

                # If winner has full max_c_len (no right padding!), slice batched cache directly
                # with zero extra commit pass! Otherwise run exact 1-pass commit on win_toks.
                if len(win_toks) == max_c_len:
                    cache = _select_cache_batch_idx(b_out.past_key_values, winner_idx)
                    next_logits = b_out.logits[winner_idx, max_c_len - 1, :]
                else:
                    next_logits = _advance_single(win_toks)

        text = _decode_clean(self.tokenizer, generated).strip()
        latency_ms = (time.monotonic() - t0) * 1000.0
        n_gen = len(generated)
        tpp = (n_gen / forward_passes) if forward_passes > 0 else 0.0

        words_out = _surface_words(text)
        oov_rate = (
            sum(1 for w in words_out if w not in index.attested_vocab) / len(words_out)
            if words_out
            else 0.0
        )
        max_jaccard = max(
            (char_4gram_jaccard(text, ex_t) for ex_t in retrieved_target_texts),
            default=0.0,
        )

        return MacroDecodeResult(
            mode=mode,
            text=text,
            token_ids=generated,
            forward_passes=forward_passes,
            tokens_generated=n_gen,
            tokens_per_pass=tpp,
            latency_ms=latency_ms,
            macro_accepts_by_type=dict(accepts),
            oov_word_rate=oov_rate,
            max_example_char4_jaccard=max_jaccard,
        )

    def _pick_lossless_draft(
        self,
        *,
        best_tid: int,
        cursor: _TrieCursor,
        index: MacroUnitIndex,
        recent_words: Sequence[str],
        max_len: int,
    ) -> tuple[tuple[int, ...], str]:
        """Select a single multi-token draft starting with *best_tid* for M3a."""
        if max_len < 2:
            return (best_tid,), "token"

        nxt_cursor = cursor.step(best_tid, index)
        if nxt_cursor is None:
            return (best_tid,), "token"

        # Determine if we are starting a new unit at a word boundary.
        at_unit_start = cursor.node_id == 0 or (
            cursor.node_id != 0
            and best_tid not in cursor.active_trie.nodes[cursor.node_id].children
        )

        if at_unit_start:
            # 0. Priority macros (e.g. Stack B book term locks / slot picks)
            for cand in index.priority_macros:
                if cand.token_ids[0] == best_tid and 2 <= len(cand.token_ids) <= max_len:
                    if cursor.is_valid_sequence(cand.token_ids, index):
                        return cand.token_ids, cand.kind

            # 1. Active skip-gram completion triggered by recent emitted words
            for rw in reversed(recent_words[-4:]):
                for cand in index.skip_triggers.get(rw, ()):
                    if cand.token_ids[0] == best_tid and 2 <= len(cand.token_ids) <= max_len:
                        if cursor.is_valid_sequence(cand.token_ids, index):
                            return cand.token_ids, "skipgram"

            # 2. Example n-grams matching last emitted word or starting with best_tid
            if recent_words:
                for cand in index.example_ngrams.get((recent_words[-1],), ()):
                    if cand.token_ids[0] == best_tid and 2 <= len(cand.token_ids) <= max_len:
                        if cursor.is_valid_sequence(cand.token_ids, index):
                            return cand.token_ids, "example_ngram"
            for cand in index.example_start_ngrams.get(best_tid, ()):
                if 2 <= len(cand.token_ids) <= max_len:
                    if cursor.is_valid_sequence(cand.token_ids, index):
                        return cand.token_ids, "example_ngram"

            # 3. Corpus n-grams
            if recent_words:
                for cand in index.corpus_ngrams.get((recent_words[-1],), ()):
                    if cand.token_ids[0] == best_tid and 2 <= len(cand.token_ids) <= max_len:
                        if cursor.is_valid_sequence(cand.token_ids, index):
                            return cand.token_ids, "corpus_ngram"
            for cand in index.corpus_start_ngrams.get(best_tid, ()):
                if 2 <= len(cand.token_ids) <= max_len:
                    if cursor.is_valid_sequence(cand.token_ids, index):
                        return cand.token_ids, "corpus_ngram"

        # 4. Forced deterministic chain inside current word
        node = nxt_cursor.active_trie.nodes[nxt_cursor.node_id]
        if node.forced_chain:
            draft = (best_tid,) + node.forced_chain[: max_len - 1]
            if len(draft) >= 2:
                return draft, "forced_chain"

        # 5. Best word completion from current trie node
        if node.best_completion and 1 + len(node.best_completion) <= max_len:
            draft = (best_tid,) + node.best_completion
            if cursor.is_valid_sequence(draft, index):
                return draft, "word"

        return (best_tid,), "token"

    def _gather_macro_candidates(
        self,
        *,
        log_probs: Any,
        lp_best: float,
        allowed: set[int],
        cursor: _TrieCursor,
        index: MacroUnitIndex,
        recent_words: Sequence[str],
        max_len: int,
    ) -> list[MacroCandidate]:
        """Gather up to ``max_candidates`` valid complete macro-units for M3b."""
        if max_len < 2:
            return []

        import torch

        # Rank valid first tokens within delta_logp_beam of lp_best.
        allowed_list = sorted(allowed - index.eos_token_ids)
        if not allowed_list:
            return []

        idx_t = torch.tensor(allowed_list, dtype=torch.long, device=log_probs.device)
        vals = log_probs[idx_t]
        order = torch.argsort(vals, descending=True)

        top_firsts: list[int] = []
        for k in order[:12].tolist():
            tid = allowed_list[k]
            if float(log_probs[tid].item()) >= lp_best - self.delta_logp_beam:
                top_firsts.append(tid)
        top_first_set = set(top_firsts)

        pool: list[MacroCandidate] = []
        seen_seqs: set[tuple[int, ...]] = set()

        def _add(tids: tuple[int, ...], surface: str, kind: str, prio: float) -> None:
            if not (1 <= len(tids) <= max_len):
                return
            if tids[0] not in top_first_set or tids in seen_seqs:
                return
            if not cursor.is_valid_sequence(tids, index):
                return
            seen_seqs.add(tids)
            pool.append(MacroCandidate(token_ids=tids, surface=surface, kind=kind, priority=prio))

        # 0. Priority macros (e.g. Stack B book term locks / slot picks)
        for cand in index.priority_macros:
            _add(cand.token_ids, cand.surface, cand.kind, cand.priority + 60.0)

        # 1. Triggered skip-grams from recent emitted words
        for rw in reversed(recent_words[-4:]):
            for cand in index.skip_triggers.get(rw, ()):
                _add(cand.token_ids, cand.surface, "skipgram", cand.priority + 50.0)

        # 2. Optional n-gram beam candidates (disabled by default to prevent example-copying)
        if self.allow_ngram_beam:
            if recent_words:
                for cand in index.example_ngrams.get((recent_words[-1],), ()):
                    _add(cand.token_ids, cand.surface, "example_ngram", cand.priority + 40.0)
            for tid in top_firsts[:6]:
                for cand in index.example_start_ngrams.get(tid, ()):
                    _add(cand.token_ids, cand.surface, "example_ngram", cand.priority + 30.0)
            if recent_words:
                for cand in index.corpus_ngrams.get((recent_words[-1],), ()):
                    _add(cand.token_ids, cand.surface, "corpus_ngram", cand.priority + 10.0)
            for tid in top_firsts[:4]:
                for cand in index.corpus_start_ngrams.get(tid, ()):
                    _add(cand.token_ids, cand.surface, "corpus_ngram", cand.priority)

        # 3. Complete word / punctuation units (length >= 1) for top first tokens
        for tid in top_firsts[:6]:
            nxt = cursor.step(tid, index)
            if nxt is None:
                continue
            node = nxt.active_trie.nodes[nxt.node_id]
            if node.is_end:
                _add((tid,), node.best_completion_surface or "", "word", float(node.word_freq))
            for wc in node.word_completions[:3]:
                full_tids = (tid,) + wc.token_ids
                _add(full_tids, wc.surface, "word", wc.priority)

        # Sort by priority + initial token log-prob, keeping top max_candidates.
        pool.sort(
            key=lambda c: -(c.priority * 0.01 + float(log_probs[c.token_ids[0]].item()))
        )
        return pool[: self.max_candidates]


def _masked_argmax(logits: Any, allowed: set[int]) -> int:
    """Return the token ID in *allowed* with highest logit."""
    import torch

    allowed_list = sorted(allowed)
    idx = torch.tensor(allowed_list, dtype=torch.long, device=logits.device)
    best_pos = int(torch.argmax(logits[idx]).item())
    return allowed_list[best_pos]


def _accepts_cache_kw(model: Any) -> bool:
    """Return True if model.forward uses ``cache`` instead of ``past_key_values``."""
    cached = getattr(model, "_macro_accepts_cache_kw", None)
    if cached is not None:
        return bool(cached)
    import inspect

    try:
        sig = inspect.signature(model.forward)
        res = "cache" in sig.parameters and "past_key_values" not in sig.parameters
    except Exception:
        res = False
    try:
        setattr(model, "_macro_accepts_cache_kw", res)
    except Exception:
        pass
    return res
