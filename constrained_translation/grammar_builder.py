"""constrained_translation.grammar_builder — Per-request XGrammar EBNF grammar.

Builds a grammar string that licenses *only* attested NFKC target surface units
plus an explicit minimal punctuation set and a canonical single-space separator.

## Grammar design

The produced grammar is valid EBNF as consumed by XGrammar.  Its structure
prevents unattested lexical concatenation (e.g. ``terreAu`` from adjacent
tokens ``terre`` + ``Au``) by requiring an explicit space separator between
every pair of lexical units:

    root           ::= translation
    translation    ::= (" ")* lex_core (" ")* "\\n"?
    lex_core       ::= tok_unit (" " tok_unit)*
    tok_unit       ::= PUNCT* attested_token PUNCT*
    PUNCT          ::= "." | "," | "!" | "?" | ";" | ":" | "'" | "\\""
    attested_token ::= "word1" | "word2" | ...

Key structural invariants
--------------------------
* Two attested surface units can **never** appear adjacent without an
  intervening ``" "`` — the separator is mandatory in ``lex_core``.
* At least one ``attested_token`` is always required (``lex_core`` →
  ``tok_unit`` → ``attested_token``).  Whitespace/punctuation-only output
  is structurally impossible.
* Canonical single space as inter-token separator; optional leading/trailing
  spaces and a single optional final newline.  No unbounded arbitrary
  whitespace sequences between tokens.
* Punctuation may be freely attached before and after any lexical unit
  (``PUNCT*`` on both sides of ``attested_token``).

Key invariants inherited from §7.6
-------------------------------------
* I2 — grammar is over surface tokens, not subword IDs.
* I3 — ``[UNK:…]`` markers are **never** included; they are inserted
  deterministically by ``UNKDetector`` after generation.
* I7 — if ``attested_vocab`` is empty, ``GrammarBuildError`` is raised
  immediately.  No silent fallback.

## Escaping

EBNF string literals are enclosed in double-quotes.  The following characters
are escaped inside those literals:

* ``"``  → ``\\"``   — closes the surrounding double-quote literal.
* ``\\`` → ``\\\\``   — backslash must be doubled first to avoid
  double-processing.

All other characters — including Unicode letters, digits, apostrophes,
brackets, and parentheses — are passed through verbatim.  XGrammar treats
everything inside double-quoted literals as a literal byte/character sequence,
so regex meta-characters like ``+``, ``*``, ``?``, ``[``, ``]`` are safe.
"""

from __future__ import annotations

import collections
import unicodedata
from typing import Any, Iterable, Optional, Sequence

from constrained_translation.protocol import UNKSpan
from constrained_translation.vocab_extractor import _split_punctuation


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class GrammarBuildError(Exception):
    """Raised when a grammar cannot be built (invariant I7).

    Attributes:
        item_id: The translation-request identifier for which building failed.
        reason:  Human-readable explanation of the failure.
    """

    def __init__(self, item_id: str, reason: str) -> None:
        super().__init__(f"[{item_id}] {reason}")
        self.item_id = item_id
        self.reason = reason


# ---------------------------------------------------------------------------
# Minimal punctuation set (plan §7.6)
# ---------------------------------------------------------------------------

_PUNCTUATION_CHARS: tuple[str, ...] = (
    ".", ",", "!", "?", ";", ":", "'", '"',
)


# ---------------------------------------------------------------------------
# Escaping helpers
# ---------------------------------------------------------------------------

def _escape_ebnf_literal(token: str) -> str:
    """Escape *token* for safe use inside a double-quoted EBNF string literal.

    Rules applied (in order):
    1. ``\\`` → ``\\\\``   — backslash must be doubled first to avoid
       double-processing.
    2. ``"``  → ``\\"``   — closes the surrounding double-quote literal.

    All other characters — Unicode letters, digits, punctuation characters
    other than the two above, combining marks — are passed through verbatim.
    XGrammar treats everything inside double-quoted literals as a literal
    character sequence, so no further escaping is required.

    Args:
        token: An NFKC-normalised surface string.

    Returns:
        The escaped string ready to be embedded as ``"<escaped>"`` in EBNF.
    """
    # Step 1: escape backslashes first (must precede all other escaping).
    token = token.replace("\\", "\\\\")
    # Step 2: escape double-quotes.
    token = token.replace('"', '\\"')
    return token


# ---------------------------------------------------------------------------
# GrammarBuilder
# ---------------------------------------------------------------------------

_CF_ALLOWLIST: frozenset[str] = frozenset({
    "\u200B",  # ZERO WIDTH SPACE
    "\u200C",  # ZERO WIDTH NON-JOINER
    "\u200D",  # ZERO WIDTH JOINER
    "\u200E",  # LEFT-TO-RIGHT MARK  — attested in bilingual corpus tokens
    "\u200F",  # RIGHT-TO-LEFT MARK  — attested in ckb tokens
})
_FORBIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn"})


def _has_forbidden_char(token: str) -> Optional[tuple[str, str]]:
    """Return (char, category) if *token* contains a forbidden control/non-graphic char."""
    for ch in token:
        cat = unicodedata.category(ch)
        if cat in _FORBIDDEN_CATEGORIES and ch not in _CF_ALLOWLIST:
            return ch, cat
    return None


def _is_layout_only(token: str) -> bool:
    """Return True if *token* consists solely of whitespace/punctuation/symbols."""
    if not token:
        return True
    for ch in token:
        cat = unicodedata.category(ch)
        if not (ch.isspace() or cat.startswith("P") or cat.startswith("S")):
            return False
    return True


def _infer_require_spaces(target_texts: Sequence[str]) -> bool:
    """Heuristically detect space-delimited scripts from support target lines."""
    non_empty = [t.strip() for t in target_texts if t and t.strip()]
    if not non_empty:
        return True
    sample = non_empty[:200]
    avg_ws_tokens = sum(len(t.split()) for t in sample) / len(sample)
    avg_chars = sum(len(t) for t in sample) / len(sample)
    # Non-spaced scripts (e.g. Burmese/Thai/Khmer/CJK) have long lines with <= 2.5 ws chunks.
    if avg_chars >= 20.0 and avg_ws_tokens < 2.5:
        return False
    return True


class GrammarBuilder:
    """Build a per-request XGrammar / llama.cpp GBNF grammar string.

    The grammar licenses *only*:
    - Attested NFKC target surface tokens supplied in ``attested_vocab``.
    - A fixed minimal punctuation set: . , ! ? ; : ' " (plus optional
      ``extra_punct`` attested in the target support corpus).
    - Optional leading/trailing spaces and a single optional final newline.
    - By default, one canonical single space as the mandatory separator
      between adjacent lexical units (prevents unattested concatenation).
      Set ``require_spaces=False`` for non-space-delimited scripts.

    [UNK:…] markers are NEVER licensed unless exact pre-detected spans are
    explicitly passed via ``allowed_unk_spans`` (invariant I3).

    Raises:
        GrammarBuildError: If ``attested_vocab`` is empty (invariant I7).
    """

    @staticmethod
    def extract_corpus_punctuation(
        target_texts: Iterable[str],
        *,
        max_chars: int = 16,
    ) -> frozenset[str]:
        """Extract top *max_chars* Unicode punctuation/symbol chars attested in *target_texts*."""
        counts: collections.Counter[str] = collections.Counter()
        for text in target_texts:
            if not text:
                continue
            nfkc = unicodedata.normalize("NFKC", text)
            for ch in nfkc:
                cat = unicodedata.category(ch)
                if (cat.startswith("P") or cat.startswith("S")) and _has_forbidden_char(ch) is None:
                    counts[ch] += 1
        return frozenset(ch for ch, _ in counts.most_common(max_chars))

    def build(
        self,
        attested_vocab: frozenset[str],
        item_id: str,
        *,
        allowed_unk_spans: tuple[UNKSpan, ...] = (),
        extra_punct: Iterable[str] = (),
        require_spaces: bool = True,
        bounded_punct: bool = False,
    ) -> str:
        """Build and return the EBNF/GBNF grammar string."""
        if not attested_vocab:
            raise GrammarBuildError(
                item_id=item_id,
                reason="attested_vocab is empty — cannot build a grammar with no tokens",
            )

        for tok in attested_vocab:
            bad = _has_forbidden_char(tok)
            if bad is not None:
                ch, cat = bad
                raise GrammarBuildError(
                    item_id=item_id,
                    reason=(
                        f"attested token {tok!r} contains a control/non-graphic "
                        f"character U+{ord(ch):04X} (Unicode category {cat})"
                    ),
                )

        token_alts: list[str] = [
            f'"{_escape_ebnf_literal(tok)}"'
            for tok in sorted(attested_vocab)
        ]

        punct_list: list[str] = list(_PUNCTUATION_CHARS)
        if extra_punct:
            seen_punct = set(punct_list)
            for ch in sorted(set(extra_punct)):
                if ch and ch not in seen_punct and _has_forbidden_char(ch) is None:
                    seen_punct.add(ch)
                    punct_list.append(ch)
        punct_alts: list[str] = [
            f'"{_escape_ebnf_literal(ch)}"'
            for ch in punct_list
        ]

        sep = '" "' if require_spaces else '" "?'

        unk_literals: list[str] = []
        if allowed_unk_spans:
            seen_unk: set[str] = set()
            for span in allowed_unk_spans:
                marker = unicodedata.normalize("NFKC", f"[UNK:{span.surface}]")
                if marker not in seen_unk and _has_forbidden_char(marker) is None:
                    seen_unk.add(marker)
                    unk_literals.append(f'"{_escape_ebnf_literal(marker)}"')

        pq = "?" if bounded_punct else "*"
        if unk_literals:
            tok_unit_rhs = f"PUNCT{pq} (attested_token | unk_marker) PUNCT{pq}"
        else:
            tok_unit_rhs = f"PUNCT{pq} attested_token PUNCT{pq}"

        lines: list[str] = [
            'root           ::= translation',
            'translation    ::= (" ")* lex_core (" ")* "\\n"?',
            f'lex_core       ::= tok_unit ({sep} tok_unit)*',
            f'tok_unit       ::= {tok_unit_rhs}',
            'PUNCT          ::= ' + ' | '.join(punct_alts),
            'attested_token ::= ' + ' | '.join(token_alts),
        ]
        if unk_literals:
            lines.append('unk_marker     ::= ' + ' | '.join(unk_literals))

        return "\n".join(lines) + "\n"

    def extract_support_core_vocab(
        self,
        target_texts: Sequence[str],
        *,
        max_vocab: int = 350,
    ) -> frozenset[str]:
        """Return frequency-ranked top *max_vocab* NFKC lexical units from *target_texts*."""
        counts: collections.Counter[str] = collections.Counter()
        for text in target_texts:
            if not text:
                continue
            for raw_tok in text.split():
                nfkc_tok = unicodedata.normalize("NFKC", raw_tok)
                for sub in _split_punctuation(nfkc_tok):
                    if sub and not _is_layout_only(sub) and _has_forbidden_char(sub) is None:
                        counts[sub] += 1
        return frozenset(tok for tok, _ in counts.most_common(max_vocab))

    def build_support_pool_grammar(
        self,
        target_texts: Sequence[str],
        item_id: str,
        *,
        max_vocab: int = 350,
        extra_vocab: Iterable[str] = (),
        allowed_unk_spans: tuple[UNKSpan, ...] = (),
        require_spaces: Optional[bool] = None,
    ) -> tuple[str, frozenset[str]]:
        """Build a GBNF grammar over the top *max_vocab* support-pool tokens unioned with *extra_vocab*."""
        core_tokens = self.extract_support_core_vocab(target_texts, max_vocab=max_vocab)
        clean_extra = frozenset(
            unicodedata.normalize("NFKC", tok)
            for tok in extra_vocab
            if tok and not _is_layout_only(tok) and _has_forbidden_char(tok) is None
        )
        top_tokens = core_tokens | clean_extra

        if not top_tokens:
            raise GrammarBuildError(
                item_id=item_id,
                reason="support pool produced empty vocabulary",
            )

        extra_punct = self.extract_corpus_punctuation(target_texts)
        req_sp = _infer_require_spaces(target_texts) if require_spaces is None else require_spaces

        grammar = self.build(
            top_tokens,
            item_id=item_id,
            allowed_unk_spans=allowed_unk_spans,
            extra_punct=extra_punct,
            require_spaces=req_sp,
        )
        return grammar, top_tokens

    def fit_sfl_parts(
        self,
        target_texts: Sequence[str],
        *,
        max_whole: int = 180,
        max_stems: int = 80,
        max_affixes: int = 16,
    ) -> dict[str, Any]:
        """Fit SFL Skip-Pheme parts ONCE per language support pool."""
        from shunt_diffusion.sfl_tokenizer import SFLTokenizer

        word_counts: collections.Counter[str] = collections.Counter()
        for text in target_texts:
            if not text:
                continue
            for raw_tok in text.split():
                nfkc_tok = unicodedata.normalize("NFKC", raw_tok)
                for sub in _split_punctuation(nfkc_tok):
                    if sub and not _is_layout_only(sub) and _has_forbidden_char(sub) is None:
                        word_counts[sub] += 1

        if not word_counts:
            raise GrammarBuildError(
                item_id="SFL_POOL",
                reason="support pool produced empty vocabulary for SFL grammar",
            )

        sfl = SFLTokenizer.fit(list(target_texts), mode="sfl_skippheme")

        prefixes = tuple(sorted(
            p for p, _ in sorted(sfl.prefixes.items(), key=lambda kv: (-kv[1], kv[0]))[:max_affixes]
            if p and _has_forbidden_char(p) is None
        ))
        suffixes = tuple(sorted(
            s for s, _ in sorted(sfl.suffixes.items(), key=lambda kv: (-kv[1], kv[0]))[:max_affixes]
            if s and _has_forbidden_char(s) is None
        ))

        whole_vocab = frozenset(tok for tok, _ in word_counts.most_common(max_whole))

        stem_counts: collections.Counter[str] = collections.Counter()
        for word, cnt in word_counts.items():
            lw = word.lower()
            best_stem = word
            matched_affix = False
            for p in prefixes:
                if lw.startswith(p) and len(word) - len(p) >= 3:
                    best_stem = word[len(p):]
                    matched_affix = True
                    break
            lc = best_stem.lower()
            for s in suffixes:
                if lc.endswith(s) and len(best_stem) - len(s) >= 3:
                    best_stem = best_stem[: len(best_stem) - len(s)]
                    matched_affix = True
                    break
            if matched_affix and len(best_stem) >= 3 and _has_forbidden_char(best_stem) is None:
                stem_counts[best_stem] += cnt

        stems = frozenset(st for st, _ in stem_counts.most_common(max_stems))
        extra_punct = self.extract_corpus_punctuation(target_texts)
        req_sp = _infer_require_spaces(target_texts)

        return {
            "whole_vocab": whole_vocab,
            "prefixes": prefixes,
            "suffixes": suffixes,
            "stems": stems,
            "extra_punct": extra_punct,
            "require_spaces": req_sp,
            "n_groups": len(sfl.groups),
            "n_skip_frames": sum(len(v) for v in sfl.clause_skip_fwd.values()),
        }

    def build_sfl_grammar_from_parts(
        self,
        whole_vocab: frozenset[str],
        prefixes: Sequence[str],
        suffixes: Sequence[str],
        stems: frozenset[str],
        extra_punct: Iterable[str],
        item_id: str,
        *,
        allowed_unk_spans: tuple[UNKSpan, ...] = (),
        require_spaces: bool = True,
    ) -> str:
        """Assemble an SFL morpheme GBNF from pre-fitted parts in <1ms."""
        if not whole_vocab:
            raise GrammarBuildError(item_id=item_id, reason="whole_vocab is empty")

        punct_list: list[str] = list(_PUNCTUATION_CHARS)
        seen_punct = set(punct_list)
        for ch in sorted(extra_punct):
            if ch and ch not in seen_punct and _has_forbidden_char(ch) is None:
                seen_punct.add(ch)
                punct_list.append(ch)
        punct_alts = [f'"{_escape_ebnf_literal(ch)}"' for ch in punct_list]

        token_alts = [f'"{_escape_ebnf_literal(tok)}"' for tok in sorted(whole_vocab)]

        unk_literals: list[str] = []
        if allowed_unk_spans:
            seen_unk: set[str] = set()
            for span in allowed_unk_spans:
                marker = unicodedata.normalize("NFKC", f"[UNK:{span.surface}]")
                if marker not in seen_unk and _has_forbidden_char(marker) is None:
                    seen_unk.add(marker)
                    unk_literals.append(f'"{_escape_ebnf_literal(marker)}"')

        has_morph = bool(stems and (prefixes or suffixes))
        unit_choices = ["attested_token"]
        if has_morph:
            unit_choices.append("morph_word")
        if unk_literals:
            unit_choices.append("unk_marker")

        sep = '" "' if require_spaces else '" "?'
        lines: list[str] = [
            'root           ::= translation',
            'translation    ::= (" ")* lex_core (" ")* "\\n"?',
            f'lex_core       ::= tok_unit ({sep} tok_unit)*',
            f'tok_unit       ::= PUNCT? ({" | ".join(unit_choices)}) PUNCT?',
            'PUNCT          ::= ' + ' | '.join(punct_alts),
            'attested_token ::= ' + ' | '.join(token_alts),
        ]
        if has_morph:
            pre_part = "morph_prefix? " if prefixes else ""
            suf_part = " morph_suffix?" if suffixes else ""
            lines.append(f'morph_word     ::= {pre_part}morph_stem{suf_part}')
            if prefixes:
                lines.append('morph_prefix   ::= ' + ' | '.join(f'"{_escape_ebnf_literal(p)}"' for p in sorted(prefixes)))
            lines.append('morph_stem     ::= ' + ' | '.join(f'"{_escape_ebnf_literal(st)}"' for st in sorted(stems)))
            if suffixes:
                lines.append('morph_suffix   ::= ' + ' | '.join(f'"{_escape_ebnf_literal(s)}"' for s in sorted(suffixes)))
        if unk_literals:
            lines.append('unk_marker     ::= ' + ' | '.join(unk_literals))

        return "\n".join(lines) + "\n"

    def build_sfl_morpheme_grammar(
        self,
        target_texts: Sequence[str],
        item_id: str,
        *,
        max_whole: int = 180,
        max_stems: int = 80,
        max_affixes: int = 16,
        extra_vocab: Iterable[str] = (),
        allowed_unk_spans: tuple[UNKSpan, ...] = (),
        require_spaces: Optional[bool] = None,
    ) -> tuple[str, frozenset[str], dict[str, Any]]:
        """Build an SFL Skip-Pheme morpheme GBNF grammar from *target_texts*."""
        parts = self.fit_sfl_parts(
            target_texts,
            max_whole=max_whole,
            max_stems=max_stems,
            max_affixes=max_affixes,
        )
        clean_extra = frozenset(
            unicodedata.normalize("NFKC", tok)
            for tok in extra_vocab
            if tok and not _is_layout_only(tok) and _has_forbidden_char(tok) is None
        )
        whole_vocab = parts["whole_vocab"] | clean_extra
        req_sp = parts["require_spaces"] if require_spaces is None else require_spaces
        grammar = self.build_sfl_grammar_from_parts(
            whole_vocab,
            parts["prefixes"],
            parts["suffixes"],
            parts["stems"],
            parts["extra_punct"],
            item_id,
            allowed_unk_spans=allowed_unk_spans,
            require_spaces=req_sp,
        )
        combined_vocab = whole_vocab | parts["stems"]
        stats: dict[str, Any] = {
            "n_whole": len(whole_vocab),
            "n_stems": len(parts["stems"]),
            "n_prefixes": len(parts["prefixes"]),
            "n_suffixes": len(parts["suffixes"]),
            "n_groups": parts["n_groups"],
            "n_skip_frames": parts["n_skip_frames"],
            "require_spaces": req_sp,
            "morpheme_parts": (
                frozenset(parts["prefixes"]),
                parts["stems"],
                frozenset(parts["suffixes"]),
            ),
        }
        return grammar, combined_vocab, stats
