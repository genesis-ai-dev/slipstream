"""Language-agnostic SFL Multi-Rank & Skip-Pheme Tokenizer fitted strictly on D_L."""

from __future__ import annotations

import collections
import math
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from shunt_diffusion.data import normalize_token, tokenize, tokenize_pairs


def discover_vowel_chars(words: Sequence[str]) -> Set[str]:
    """Script-blind vowel + combining-mark discovery via Unicode Mn + Sukhotin's algorithm."""
    marks: Set[str] = set()
    chars_set: Set[str] = set()
    for w in words:
        for ch in w:
            if unicodedata.category(ch) == "Mn":
                marks.add(ch)
            elif unicodedata.category(ch)[0] in ("L",):
                chars_set.add(ch)

    if len(chars_set) < 4:
        return marks

    alphabet = sorted(chars_set)
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    n = len(alphabet)
    adj = [[0] * n for _ in range(n)]

    for w in words:
        base_chars = [ch for ch in w if ch in idx_map]
        for i in range(len(base_chars) - 1):
            a = idx_map[base_chars[i]]
            b = idx_map[base_chars[i + 1]]
            if a != b:
                adj[a][b] += 1
                adj[b][a] += 1

    scores = [sum(adj[i]) for i in range(n)]
    vowels_idx: Set[int] = set()
    max_vowels = max(2, min(14, n // 3))

    while len(vowels_idx) < max_vowels:
        best_i = -1
        best_s = 0
        for i in range(n):
            if i not in vowels_idx and scores[i] > best_s:
                best_s = scores[i]
                best_i = i
        if best_i < 0:
            break
        vowels_idx.add(best_i)
        for j in range(n):
            if j not in vowels_idx:
                scores[j] -= 2 * adj[best_i][j]

    discovered = {alphabet[i] for i in vowels_idx} | marks
    return discovered


def _shannon_entropy(counter: collections.Counter) -> float:
    tot = sum(counter.values())
    if tot <= 0:
        return 0.0
    h = 0.0
    for c in counter.values():
        p = c / tot
        if p > 0:
            h -= p * math.log2(p)
    return h


def _interleave_skeleton(tpl: str, sk: str) -> str:
    """Losslessly reconstruct surface word from ◈template and ◊skeleton."""
    out: List[str] = []
    sk_i = 0
    for ch in tpl:
        if ch == "_":
            if sk_i < len(sk):
                out.append(sk[sk_i])
                sk_i += 1
        else:
            out.append(ch)
    if sk_i < len(sk):
        out.append(sk[sk_i:])
    return "".join(out)


@dataclass
class SFLTokenizer:
    """Zero-pretraining multi-rank SFL tokenizer supporting:
      - 'whole_word'    (T0 baseline)
      - 'morph_group'   (T1: MDL morphemes + cross-space SFL SentencePiece groups)
      - 'sfl_skippheme' (T2: T1 + circumfixes, skeletal skip-phemes, clause skip-frames)
    """

    mode: str = "whole_word"
    vowels: Set[str] = field(default_factory=set)
    whole_vocab: Set[str] = field(default_factory=set)
    prefixes: Dict[str, float] = field(default_factory=dict)
    suffixes: Dict[str, float] = field(default_factory=dict)
    circumfixes: Dict[Tuple[str, str], float] = field(default_factory=dict)
    skeleton_vocab: Set[str] = field(default_factory=set)
    template_vocab: Set[str] = field(default_factory=set)
    groups: List[Tuple[str, str]] = field(default_factory=list)
    clause_skip_fwd: Dict[str, Dict[str, float]] = field(default_factory=dict)
    clause_skip_rev: Dict[str, Dict[str, float]] = field(default_factory=dict)
    _word_cache: Dict[str, List[str]] = field(default_factory=dict)

    @classmethod
    def fit(cls, texts: Sequence[str], mode: str = "sfl_skippheme") -> "SFLTokenizer":
        if mode not in ("whole_word", "morph_group", "sfl_skippheme"):
            raise ValueError(f"Unknown SFLTokenizer mode: {mode}")

        tok = cls(mode=mode)
        if mode == "whole_word":
            return tok

        sent_words: List[List[str]] = [tokenize(t, lowercase=True) for t in texts if t.strip()]
        word_counts: collections.Counter = collections.Counter()
        for sws in sent_words:
            word_counts.update(sws)

        vocab_words = list(word_counts.keys())
        tok.vowels = discover_vowel_chars(vocab_words)
        min_whole_freq = 4 if len(sent_words) >= 500 else 3
        tok.whole_vocab = {w for w, cnt in word_counts.items() if cnt >= min_whole_freq}
        min_stem_types = 4 if len(sent_words) >= 400 else 3

        # 1. Discover MDL + branching-entropy prefixes and suffixes (affix len >= 2, stem >= 3)
        pre_stems: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        suf_stems: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for w, cnt in word_counts.items():
            lw = len(w)
            for k in range(2, 5):
                if lw - k >= 3:
                    pre = w[:k]
                    stem_p = w[k:]
                    pre_stems[pre][stem_p] += 1
                    suf = w[lw - k :]
                    stem_s = w[: lw - k]
                    suf_stems[suf][stem_s] += 1

        pre_scored: List[Tuple[float, str]] = []
        for pre, sc in pre_stems.items():
            n_st = len(sc)
            if n_st < min_stem_types:
                continue
            h = _shannon_entropy(sc)
            mdl = len(pre) * (n_st - 1) - (len(pre) + 2)
            if mdl > 0 and h >= 1.5:
                pre_scored.append((mdl * (1.0 + 0.2 * h), pre))
        pre_scored.sort(reverse=True)
        tok.prefixes = {p: sc for sc, p in pre_scored[:40]}

        suf_scored: List[Tuple[float, str]] = []
        for suf, sc in suf_stems.items():
            n_st = len(sc)
            if n_st < min_stem_types:
                continue
            h = _shannon_entropy(sc)
            mdl = len(suf) * (n_st - 1) - (len(suf) + 2)
            if mdl > 0 and h >= 1.5:
                suf_scored.append((mdl * (1.0 + 0.2 * h), suf))
        suf_scored.sort(reverse=True)
        tok.suffixes = {s: sc for sc, s in suf_scored[:60]}

        # 2. Word-level skip-phemes (T2 only): Circumfixes + Skeletal templates
        if mode == "sfl_skippheme":
            circ_stems: Dict[Tuple[str, str], collections.Counter] = collections.defaultdict(
                collections.Counter
            )
            pre_type_cnt: collections.Counter = collections.Counter()
            suf_type_cnt: collections.Counter = collections.Counter()
            eligible_circ_words = 0

            for w in vocab_words:
                lw = len(w)
                if lw < 5:
                    continue
                eligible_circ_words += 1
                seen_p = set()
                seen_s = set()
                for kp in range(2, 5):
                    pre = w[:kp]
                    if pre not in tok.prefixes and kp > 2:
                        continue
                    for ks in range(2, 5):
                        if lw - kp - ks < 3:
                            continue
                        suf = w[lw - ks :]
                        if suf not in tok.suffixes and ks > 2:
                            continue
                        stem = w[kp : lw - ks]
                        circ_stems[(pre, suf)][stem] += 1
                        if pre not in seen_p:
                            pre_type_cnt[pre] += 1
                            seen_p.add(pre)
                        if suf not in seen_s:
                            suf_type_cnt[suf] += 1
                            seen_s.add(suf)

            circ_scored: List[Tuple[float, Tuple[str, str]]] = []
            denom_c = max(1, eligible_circ_words)
            for (pre, suf), sc in circ_stems.items():
                n_st = len(sc)
                if n_st < min_stem_types:
                    continue
                h_int = _shannon_entropy(sc)
                p_joint = n_st / denom_c
                p_pre = max(1, pre_type_cnt[pre]) / denom_c
                p_suf = max(1, suf_type_cnt[suf]) / denom_c
                pmi = math.log2(max(1e-12, p_joint / (p_pre * p_suf)))
                if pmi >= 1.0 and h_int >= 1.5:
                    circ_scored.append((pmi * h_int * math.log1p(n_st), (pre, suf)))
            circ_scored.sort(reverse=True)
            tok.circumfixes = {pair: sc for sc, pair in circ_scored[:30]}

            # Skeletal skip-phemes (Semitic roots / vowel-harmony patterns)
            sk_to_tpls: Dict[str, Set[str]] = collections.defaultdict(set)
            tpl_to_sks: Dict[str, Set[str]] = collections.defaultdict(set)
            for w in vocab_words:
                if len(w) < 4 or "_" in w:
                    continue
                sk_chars: List[str] = []
                tpl_chars: List[str] = []
                for ch in w:
                    if ch in tok.vowels:
                        tpl_chars.append(ch)
                    else:
                        sk_chars.append(ch)
                        tpl_chars.append("_")
                sk = "".join(sk_chars)
                tpl = "".join(tpl_chars)
                if 3 <= len(sk) <= 4 and len(tpl) <= 10 and len(tpl) > len(sk):
                    sk_to_tpls[sk].add(tpl)
                    tpl_to_sks[tpl].add(sk)

            min_fam = 3
            tok.skeleton_vocab = {sk for sk, tset in sk_to_tpls.items() if len(tset) >= min_fam}
            tok.template_vocab = {tpl for tpl, sset in tpl_to_sks.items() if len(sset) >= min_fam}

        # 3. Above-word SFL Group "SentencePieces" (across space, post-morpheme)
        morph_sents = [tok._segment_sentence_words(sws) for sws in sent_words]
        min_group_freq = 5 if len(sent_words) >= 500 else 3

        uni_cnt: collections.Counter = collections.Counter()
        bi_cnt: collections.Counter = collections.Counter()
        right_dist: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        total_toks = 0
        for ms in morph_sents:
            total_toks += len(ms)
            uni_cnt.update(ms)
            for i in range(len(ms) - 1):
                a, b = ms[i], ms[i + 1]
                # Only merge standalone words/stems across whitespace (never attach affixes/skip-tags across words)
                if any(ch in a for ch in ("+", "«", "◈", "◊")) or any(ch in b for ch in ("+", "«", "◈", "◊")):
                    continue
                bi_cnt[(a, b)] += 1
                right_dist[a][b] += 1

        total_toks = max(1, total_toks)
        group_scored: List[Tuple[float, Tuple[str, str]]] = []
        for (a, b), cnt in bi_cnt.items():
            if cnt < min_group_freq:
                continue
            p_ab = cnt / total_toks
            p_a = uni_cnt[a] / total_toks
            p_b = uni_cnt[b] / total_toks
            pmi = math.log2(max(1e-12, p_ab / max(1e-12, p_a * p_b)))
            cond_p = cnt / max(1, uni_cnt[a])
            if pmi >= 2.0 and cond_p >= 0.18:
                group_scored.append((pmi * math.log1p(cnt), (a, b)))
        group_scored.sort(reverse=True)
        tok.groups = [pair for _, pair in group_scored[:120]]

        # 4. Clause-level discontinuous skip-frames (T2 only): high exterior PMI + high interior entropy
        if mode == "sfl_skippheme":
            grouped_sents = [tok._apply_groups(ms) for ms in morph_sents]
            g_uni: collections.Counter = collections.Counter()
            for gs in grouped_sents:
                g_uni.update(gs)
            top_anchors = {
                w
                for w, _ in g_uni.most_common(65)
                if w and not any(ch in w for ch in ("+", "«", "◈", "◊"))
            }
            top6 = {w for w, _ in g_uni.most_common(6)}
            skip_interiors: Dict[Tuple[str, str], collections.Counter] = collections.defaultdict(
                collections.Counter
            )
            total_window_pairs = 0
            for gs in grouped_sents:
                lg = len(gs)
                for i in range(lg):
                    wl = gs[i]
                    if wl not in top_anchors:
                        continue
                    for j in range(i + 2, min(lg, i + 7)):
                        total_window_pairs += 1
                        wr = gs[j]
                        if wr == wl or wr not in top_anchors:
                            continue
                        mid = " ".join(gs[i + 1 : j])
                        skip_interiors[(wl, wr)][mid] += 1

            min_frame_freq = 5 if len(sent_words) >= 500 else 3
            tot_g = max(1, sum(g_uni.values()))
            tot_win = max(1, total_window_pairs)
            fwd: Dict[str, Dict[str, float]] = collections.defaultdict(dict)
            rev: Dict[str, Dict[str, float]] = collections.defaultdict(dict)
            frame_scored: List[Tuple[float, str, str, float]] = []
            for (wl, wr), icnt in skip_interiors.items():
                if wl == wr:
                    continue
                cnt = sum(icnt.values())
                if cnt < min_frame_freq:
                    continue
                if wl in top6 and wr in top6:
                    rev_cnt = sum(skip_interiors.get((wr, wl), {}).values())
                    if min(cnt, rev_cnt) / max(1, max(cnt, rev_cnt)) > 0.65:
                        continue
                h_mid = _shannon_entropy(icnt)
                p_lr = cnt / tot_win
                p_l = g_uni[wl] / tot_g
                p_r = g_uni[wr] / tot_g
                pmi = math.log2(max(1e-12, p_lr / max(1e-12, p_l * p_r)))
                if pmi >= 0.8 and h_mid >= 1.8:
                    frame_scored.append((pmi * h_mid * math.log1p(cnt), wl, wr, pmi))
            frame_scored.sort(reverse=True)
            for _, wl, wr, pmi in frame_scored[:40]:
                fwd[wl][wr] = pmi
                rev[wr][wl] = pmi
            tok.clause_skip_fwd = dict(fwd)
            tok.clause_skip_rev = dict(rev)

        return tok

    def _segment_word(self, w: str) -> List[str]:
        if self.mode == "whole_word":
            return [w]
        if w in self.whole_vocab:
            return [w]
        cached = self._word_cache.get(w)
        if cached is not None:
            return cached

        lw = len(w)
        # Check circumfix first (T2)
        if self.mode == "sfl_skippheme" and self.circumfixes and lw >= 6:
            best_circ: Optional[Tuple[str, str, str]] = None
            best_sc = -1.0
            for (pre, suf), sc in self.circumfixes.items():
                if lw - len(pre) - len(suf) >= 3 and w.startswith(pre) and w.endswith(suf):
                    if sc > best_sc:
                        best_sc = sc
                        best_circ = (pre, suf, w[len(pre) : lw - len(suf)])
            if best_circ is not None:
                pre, suf, stem = best_circ
                res = [f"«{pre}___{suf}»", stem]
                self._word_cache[w] = res
                return res

        # Check skeletal skip-pheme (T2)
        if self.mode == "sfl_skippheme" and self.skeleton_vocab and lw >= 4 and "_" not in w:
            sk_chars: List[str] = []
            tpl_chars: List[str] = []
            for ch in w:
                if ch in self.vowels:
                    tpl_chars.append(ch)
                else:
                    sk_chars.append(ch)
                    tpl_chars.append("_")
            sk = "".join(sk_chars)
            tpl = "".join(tpl_chars)
            if sk in self.skeleton_vocab and tpl in self.template_vocab:
                res = [f"◈{tpl}", f"◊{sk}"]
                self._word_cache[w] = res
                return res

        # Concatenative prefix + stem + suffix (MDL choice, affix >= 2, stem >= 3)
        best_pre = ""
        best_pre_sc = 0.0
        for kp in range(2, min(5, lw - 2)):
            pre = w[:kp]
            sc = self.prefixes.get(pre, 0.0)
            if sc > best_pre_sc:
                best_pre_sc = sc
                best_pre = pre

        rem_start = len(best_pre)
        rem_len = lw - rem_start
        best_suf = ""
        best_suf_sc = 0.0
        for ks in range(2, min(5, rem_len - 2)):
            suf = w[lw - ks :]
            sc = self.suffixes.get(suf, 0.0)
            if sc > best_suf_sc:
                best_suf_sc = sc
                best_suf = suf

        stem = w[rem_start : lw - len(best_suf)]
        out: List[str] = []
        if best_pre:
            out.append(f"{best_pre}+")
        out.append(stem)
        if best_suf:
            out.append(f"+{best_suf}")

        self._word_cache[w] = out
        return out

    def _segment_sentence_words(self, words: Sequence[str]) -> List[str]:
        out: List[str] = []
        for w in words:
            out.extend(self._segment_word(w))
        return out

    def _apply_groups(self, tokens: List[str]) -> List[str]:
        if not self.groups or len(tokens) < 2:
            return tokens
        group_set = set(self.groups)
        # Apply greedy merge over pair set (2 passes catches 3-word phrases cleanly)
        cur = list(tokens)
        for _ in range(2):
            merged: List[str] = []
            i = 0
            while i < len(cur):
                if i + 1 < len(cur) and (cur[i], cur[i + 1]) in group_set:
                    merged.append(f"{cur[i]}▁{cur[i + 1]}")
                    i += 2
                else:
                    merged.append(cur[i])
                    i += 1
            cur = merged
        return cur

    def encode(self, text: str) -> List[str]:
        """Encode surface text into SFL tokens (normalized)."""
        words = tokenize(text, lowercase=True)
        if self.mode == "whole_word":
            return words
        segs = self._segment_sentence_words(words)
        return self._apply_groups(segs)

    def encode_pairs(self, text: str) -> Tuple[List[str], List[str]]:
        """Return (norm_tokens, display_tokens) of identical length."""
        if self.mode == "whole_word":
            return tokenize_pairs(text)
        toks = self.encode(text)
        return toks, list(toks)

    def detokenize(self, tokens: Sequence[str], strip_blanks: bool = False) -> str:
        """Recombine SFL tokens (including circumfixes, skeletons, morphemes, and blanks) into text."""
        if self.mode == "whole_word":
            parts = [t for t in tokens if t and not (strip_blanks and t.startswith("[___:"))]
            return " ".join(parts) if parts else "..."

        # Expand ▁ groups back into token sequence first
        flat: List[str] = []
        for t in tokens:
            if not t:
                continue
            if "▁" in t:
                flat.extend(t.split("▁"))
            else:
                flat.append(t)

        words: List[str] = []
        i = 0
        n = len(flat)
        while i < n:
            t = flat[i]
            # 1. Circumfix skip-pheme «pre___suf» + next token (or blank)
            if t.startswith("«") and t.endswith("»") and "___" in t:
                inner = t[1:-1]
                pre, suf = inner.split("___", 1)
                if i + 1 < n:
                    nxt = flat[i + 1]
                    if nxt.startswith("[___:"):
                        if not strip_blanks:
                            words.append(f"{pre}-{nxt}-{suf}")
                        i += 2
                        continue
                    elif nxt[0] not in ("«", "◈", "◊") and not nxt.startswith("+"):
                        stem = nxt[:-1] if nxt.endswith("+") else nxt
                        words.append(f"{pre}{stem}{suf}")
                        i += 2
                        continue
                if not strip_blanks:
                    words.append(f"{pre}-[___]-{suf}")
                i += 1
                continue

            # 2. Skeletal skip-pheme ◈tpl + ◊sk
            if t.startswith("◈"):
                tpl = t[1:]
                if i + 1 < n and flat[i + 1].startswith("◊"):
                    sk = flat[i + 1][1:]
                    words.append(_interleave_skeleton(tpl, sk))
                    i += 2
                    continue
                elif i + 1 < n and flat[i + 1].startswith("[___:"):
                    if not strip_blanks:
                        words.append(flat[i + 1])
                    i += 2
                    continue
                else:
                    bare = tpl.replace("_", "")
                    if bare:
                        words.append(bare)
                    i += 1
                    continue

            if t.startswith("◊"):
                words.append(t[1:])
                i += 1
                continue

            # 3. Concatenative prefix+/stem/+suffix sequence
            cur_word_parts: List[str] = []
            consumed = False
            while i < n and flat[i].endswith("+") and len(flat[i]) > 1:
                cur_word_parts.append(flat[i][:-1])
                i += 1
                consumed = True
            if consumed:
                if i < n and flat[i][0] not in ("«", "◈", "◊"):
                    nxt = flat[i]
                    if nxt.startswith("[___:"):
                        if strip_blanks:
                            cur_word_parts.clear()
                        else:
                            cur_word_parts.append("-" + nxt)
                        i += 1
                    elif not nxt.startswith("+"):
                        cur_word_parts.append(nxt)
                        i += 1
                while i < n and flat[i].startswith("+") and len(flat[i]) > 1:
                    if cur_word_parts:
                        cur_word_parts.append(flat[i][1:])
                    i += 1
                w_joined = "".join(cur_word_parts)
                if w_joined:
                    words.append(w_joined)
                continue

            if t.startswith("+") and len(t) > 1:
                if words:
                    words[-1] = words[-1] + t[1:]
                else:
                    words.append(t[1:])
                i += 1
                continue

            if t.startswith("[___:"):
                if not strip_blanks:
                    words.append(t)
                i += 1
                continue

            words.append(t)
            i += 1

        return " ".join(words) if words else "..."

    def summary_stats(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "num_vowels": len(self.vowels),
            "num_prefixes": len(self.prefixes),
            "num_suffixes": len(self.suffixes),
            "num_circumfixes": len(self.circumfixes),
            "num_skeletons": len(self.skeleton_vocab),
            "num_templates": len(self.template_vocab),
            "num_groups": len(self.groups),
            "num_clause_frames": sum(len(v) for v in self.clause_skip_fwd.values()),
            "sample_prefixes": list(self.prefixes.keys())[:6],
            "sample_suffixes": list(self.suffixes.keys())[:6],
            "sample_circumfixes": [f"{p}___{s}" for p, s in list(self.circumfixes.keys())[:5]],
            "sample_templates": list(self.template_vocab)[:5],
            "sample_groups": [f"{a}▁{b}" for a, b in self.groups[:6]],
            "sample_clause_frames": [
                f"{wl} ___ {wr}"
                for wl, rmap in list(self.clause_skip_fwd.items())[:5]
                for wr in list(rmap.keys())[:1]
            ],
        }
