"""Language-agnostic IBM1 support model, candidate pool builder, and dynamic relational features."""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from shunt_diffusion.data import tokenize, tokenize_pairs

MAX_SLOTS = 40
CAND_POOL_SIZE = 48
BLANK_IDX = CAND_POOL_SIZE  # 48
F_STATIC = 12
F_DYN = 8
NULL_SRC = "<NULL>"
BOS_TOK = "<BOS>"
EOS_TOK = "<EOS>"


@dataclass
class BookEpisode:
    """Self-contained episode for one book/chapter in one target language (zero language IDs)."""

    book: str
    vrefs: List[str]
    src_texts: List[str]
    tgt_texts: List[str]
    src_tokens: List[List[str]]
    tgt_tokens: List[List[str]]
    tgt_surface: List[List[str]]
    slot_lengths: np.ndarray  # [V] int64 (gold or predicted)
    cand_pool: List[List[str]]  # [V][C] normalized target word ("" if padded)
    cand_display: List[List[str]]  # [V][C] display surface form
    slot_src_tok: List[List[str]]  # [V][L] primary aligned source word per slot
    slot_is_content: np.ndarray  # [V, L] bool
    recurring_src_words: Set[str]
    a_src: np.ndarray  # [V, V] float32 source discourse affinity
    static_feats: np.ndarray  # [V, L, C, F_STATIC] float32 or float16
    gold_labels: Optional[np.ndarray] = None  # [V, L] int64 in [0..C] (C == BLANK_IDX)
    is_true_oov: Optional[np.ndarray] = None  # [V, L] bool (gold token unseen in support)
    cand_best_src_idx: Optional[np.ndarray] = None  # [V, C] int32 (-1 if none)
    cand_is_closed: Optional[np.ndarray] = None  # [V, C] bool
    tgt_tokenizer: Optional[Any] = None


@dataclass
class LeanSupport:
    """Compact runtime-only support tables for fast dynamic feature computation & training."""

    src_support_count: Dict[str, int]
    tgt_vocab: Set[str]
    tgt_count: Dict[str, int]
    total_tgt_tokens: int
    bigram_counts: Dict[str, Dict[str, int]]
    left_total: Dict[str, int]
    skip_counts: Dict[str, Dict[str, int]]
    skip_total: Dict[str, int]
    clause_skip_fwd: Dict[str, Dict[str, float]] = field(default_factory=dict)
    clause_skip_rev: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def bigram_log_prob(self, prev_w: str, next_w: str) -> float:
        unigram = (self.tgt_count.get(next_w, 0) + 0.5) / (
            self.total_tgt_tokens + 0.5 * (len(self.tgt_vocab) + 1)
        )
        tot = self.left_total.get(prev_w, 0)
        if tot == 0:
            lp = math.log(unigram)
        else:
            cnt = self.bigram_counts.get(prev_w, {}).get(next_w, 0)
            p = (cnt + 4.0 * unigram) / (tot + 4.0)
            lp = math.log(max(1e-9, p))
        return float(max(-12.0, lp) / 6.0)

    def skip_log_prob(self, w1: str, w3: str) -> float:
        unigram = (self.tgt_count.get(w3, 0) + 0.5) / (
            self.total_tgt_tokens + 0.5 * (len(self.tgt_vocab) + 1)
        )
        tot = self.skip_total.get(w1, 0)
        if tot == 0:
            lp = math.log(unigram)
        else:
            cnt = self.skip_counts.get(w1, {}).get(w3, 0)
            p = (cnt + 6.0 * unigram) / (tot + 6.0)
            lp = math.log(max(1e-9, p))
        return float(max(-12.0, lp) / 6.0)


class SupportModel:
    """Statistics & IBM1 alignments learned strictly from one language's support set D_L."""

    def __init__(
        self,
        src_texts: Sequence[str],
        tgt_texts: Sequence[str],
        em_iters: int = 5,
        top_k_ibm: int = 24,
        src_tokenizer: Optional[Any] = None,
        tgt_tokenizer: Optional[Any] = None,
    ) -> None:
        self.num_pairs = len(src_texts)
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.clause_skip_fwd: Dict[str, Dict[str, float]] = (
            dict(tgt_tokenizer.clause_skip_fwd) if tgt_tokenizer is not None else {}
        )
        self.clause_skip_rev: Dict[str, Dict[str, float]] = (
            dict(tgt_tokenizer.clause_skip_rev) if tgt_tokenizer is not None else {}
        )
        self.src_sents: List[List[str]] = []
        self.tgt_sents: List[List[str]] = []
        self.tgt_surf_counts: Dict[str, collections.Counter] = collections.defaultdict(
            collections.Counter
        )

        src_df: collections.Counter = collections.Counter()
        self.src_support_count: collections.Counter = collections.Counter()
        self.tgt_count: collections.Counter = collections.Counter()
        self.bigram_counts: Dict[str, collections.Counter] = collections.defaultdict(
            collections.Counter
        )
        self.skip_counts: Dict[str, collections.Counter] = collections.defaultdict(
            collections.Counter
        )
        self.left_total: collections.Counter = collections.Counter()
        self.skip_total: collections.Counter = collections.Counter()

        ratios: List[float] = []
        for s_txt, t_txt in zip(src_texts, tgt_texts):
            s_toks = src_tokenizer.encode(s_txt) if src_tokenizer is not None else tokenize(s_txt, lowercase=True)
            if tgt_tokenizer is not None:
                t_norm, t_surf = tgt_tokenizer.encode_pairs(t_txt)
            else:
                t_norm, t_surf = tokenize_pairs(t_txt)
            if not s_toks or not t_norm:
                continue
            self.src_sents.append(s_toks)
            self.tgt_sents.append(t_norm)
            ratios.append(len(t_norm) / max(1, len(s_toks)))

            for sw in set(s_toks):
                src_df[sw] += 1
            for sw in s_toks:
                self.src_support_count[sw] += 1
            for tw, ts in zip(t_norm, t_surf):
                self.tgt_count[tw] += 1
                self.tgt_surf_counts[tw][ts] += 1

            padded = [BOS_TOK] + t_norm + [EOS_TOK]
            for i in range(len(padded) - 1):
                w1, w2 = padded[i], padded[i + 1]
                self.bigram_counts[w1][w2] += 1
                self.left_total[w1] += 1
            for i in range(len(padded) - 2):
                w1, w3 = padded[i], padded[i + 2]
                self.skip_counts[w1][w3] += 1
                self.skip_total[w1] += 1

        n_docs = max(1, len(self.src_sents))
        self.src_idf: Dict[str, float] = {
            w: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for w, df in src_df.items()
        }
        self.default_src_idf = math.log(n_docs + 1.0) + 1.0

        self.total_tgt_tokens = max(1, sum(self.tgt_count.values()))
        self.tgt_vocab: Set[str] = set(self.tgt_count.keys())

        # Target Zipf rank and closed-class set (top 40 most frequent target tokens)
        ranked_tgt = [w for w, _ in self.tgt_count.most_common()]
        self.tgt_zipf_rank: Dict[str, float] = {}
        denom = max(1, len(ranked_tgt) - 1)
        for r, w in enumerate(ranked_tgt):
            self.tgt_zipf_rank[w] = 1.0 - (r / denom)
        self.closed_class_tokens: List[str] = ranked_tgt[:40]
        self.closed_class_set: Set[str] = set(self.closed_class_tokens)

        self.tgt_display: Dict[str, str] = {
            w: cnt.most_common(1)[0][0] for w, cnt in self.tgt_surf_counts.items()
        }

        if ratios:
            mean_r = float(np.mean(ratios))
            self.fertility = float(np.clip(mean_r, 0.5, 2.5))
            self.length_std = float(np.std(ratios))
        else:
            self.fertility = 1.0
            self.length_std = 0.2

        # Fit bidirectional sparse IBM1
        self.t_s2t = self._fit_ibm1(
            self.src_sents, self.tgt_sents, em_iters=em_iters, top_k=top_k_ibm
        )
        self.t_t2s = self._fit_ibm1(
            self.tgt_sents, self.src_sents, em_iters=em_iters, top_k=top_k_ibm
        )

        # Estimate expected relative position for each source word
        pos_sum: Dict[str, float] = collections.defaultdict(float)
        pos_w: Dict[str, float] = collections.defaultdict(float)
        for s_toks, t_toks in zip(self.src_sents, self.tgt_sents):
            ls = max(1, len(s_toks))
            lt = max(1, len(t_toks))
            for j, tw in enumerate(t_toks):
                rj = j / max(1, lt - 1) if lt > 1 else 0.5
                best_s = None
                best_p = 0.0
                for sw in s_toks:
                    p = self.t_s2t.get(sw, {}).get(tw, 0.0)
                    if p > best_p:
                        best_p = p
                        best_s = sw
                if best_s is not None and best_p > 0.05:
                    pos_sum[best_s] += rj * best_p
                    pos_w[best_s] += best_p
        self.src_rel_pos: Dict[str, float] = {
            sw: pos_sum[sw] / pos_w[sw] for sw in pos_sum if pos_w[sw] > 0
        }

        # Build sparse TF-IDF inverted index for fast nearest-neighbor support retrieval
        self.support_tfidf: List[Dict[str, float]] = []
        self.inv_index: Dict[str, List[int]] = collections.defaultdict(list)
        for idx, s_toks in enumerate(self.src_sents):
            tf = collections.Counter(s_toks)
            vec: Dict[str, float] = {}
            norm_sq = 0.0
            for sw, cnt in tf.items():
                w = (1.0 + math.log(cnt)) * self.src_idf.get(sw, self.default_src_idf)
                vec[sw] = w
                norm_sq += w * w
            inv_n = 1.0 / math.sqrt(max(1e-12, norm_sq))
            for sw in vec:
                vec[sw] *= inv_n
                self.inv_index[sw].append(idx)
            self.support_tfidf.append(vec)

    @staticmethod
    def _fit_ibm1(
        src_sents: List[List[str]],
        tgt_sents: List[List[str]],
        em_iters: int = 5,
        top_k: int = 24,
    ) -> Dict[str, Dict[str, float]]:
        if not src_sents or not tgt_sents:
            return {}

        # Map unique source & target tokens to dense integer IDs (0 == NULL_SRC).
        src_vocab: Dict[str, int] = {NULL_SRC: 0}
        tgt_vocab: Dict[str, int] = {}
        occ_s_parts: List[np.ndarray] = []
        occ_t_parts: List[np.ndarray] = []
        occ_tpos_parts: List[np.ndarray] = []
        tpos_offset = 0

        for s_toks, t_toks in zip(src_sents, tgt_sents):
            if not t_toks:
                continue
            s_ids: List[int] = [0]
            for sw in s_toks:
                sid = src_vocab.get(sw)
                if sid is None:
                    sid = len(src_vocab)
                    src_vocab[sw] = sid
                s_ids.append(sid)

            t_ids: List[int] = []
            for tw in t_toks:
                tid = tgt_vocab.get(tw)
                if tid is None:
                    tid = len(tgt_vocab)
                    tgt_vocab[tw] = tid
                t_ids.append(tid)

            m = len(s_ids)
            n = len(t_ids)
            s_arr_v = np.asarray(s_ids, dtype=np.int32)
            t_arr_v = np.asarray(t_ids, dtype=np.int32)
            tpos_v = np.arange(tpos_offset, tpos_offset + n, dtype=np.int64)
            tpos_offset += n

            occ_s_parts.append(np.repeat(s_arr_v, n))
            occ_t_parts.append(np.tile(t_arr_v, m))
            occ_tpos_parts.append(np.tile(tpos_v, m))

        if not occ_s_parts or not tgt_vocab:
            return {}

        n_s = len(src_vocab)
        n_t = len(tgt_vocab)
        n_tpos = tpos_offset
        occ_s = np.concatenate(occ_s_parts)
        occ_t = np.concatenate(occ_t_parts)
        occ_tpos = np.concatenate(occ_tpos_parts)

        pair_keys = occ_s.astype(np.int64) * np.int64(n_t) + occ_t.astype(np.int64)
        uniq_keys, occ_edge = np.unique(pair_keys, return_inverse=True)
        edge_s = (uniq_keys // np.int64(n_t)).astype(np.int32)
        edge_t = (uniq_keys % np.int64(n_t)).astype(np.int32)
        n_edges = len(uniq_keys)

        deg = np.bincount(edge_s, minlength=n_s)
        t_prob = (1.0 / np.maximum(1, deg)[edge_s]).astype(np.float64)

        for _ in range(em_iters):
            p_occ = t_prob[occ_edge]
            z = np.bincount(occ_tpos, weights=p_occ, minlength=n_tpos)
            inv_z = np.where(z > 1e-15, 1.0 / np.maximum(1e-15, z), 0.0)
            w_occ = p_occ * inv_z[occ_tpos]
            counts = np.bincount(occ_edge, weights=w_occ, minlength=n_edges)
            totals = np.bincount(edge_s, weights=counts, minlength=n_s)
            t_prob = np.where(
                totals[edge_s] > 1e-12,
                counts / np.maximum(1e-12, totals[edge_s]),
                0.0,
            )

        id_to_src = [None] * n_s
        for sw, sid in src_vocab.items():
            id_to_src[sid] = sw
        id_to_tgt = [""] * n_t
        for tw, tid in tgt_vocab.items():
            id_to_tgt[tid] = tw

        # Since np.unique returns keys sorted by (edge_s, edge_t), each source token's edges
        # form one contiguous slice! Slice & argpartition in vectorized slices.
        pruned: Dict[str, Dict[str, float]] = {}
        starts = np.searchsorted(edge_s, np.arange(n_s), side="left")
        ends = np.searchsorted(edge_s, np.arange(n_s), side="right")
        for sid in range(1, n_s):
            lo, hi = int(starts[sid]), int(ends[sid])
            if lo >= hi:
                continue
            probs_s = t_prob[lo:hi]
            tgts_s = edge_t[lo:hi]
            if hi - lo > top_k:
                top_local = np.argpartition(probs_s, -top_k)[-top_k:]
                order = top_local[np.argsort(-probs_s[top_local])]
            else:
                order = np.argsort(-probs_s)
            sw = id_to_src[sid]
            assert sw is not None
            d_s: Dict[str, float] = {}
            for idx_k in order:
                p_val = float(probs_s[idx_k])
                if p_val > 1e-4:
                    d_s[id_to_tgt[int(tgts_s[idx_k])]] = p_val
            if d_s:
                pruned[sw] = d_s
        return pruned

    def retrieve_neighbors(
        self, src_toks: Sequence[str], top_k: int = 5
    ) -> List[Tuple[int, float]]:
        """Retrieve top-k nearest support verses by source TF-IDF cosine."""
        if not src_toks or not self.support_tfidf:
            return []
        tf = collections.Counter(src_toks)
        q_vec: Dict[str, float] = {}
        norm_sq = 0.0
        for sw, cnt in tf.items():
            w = (1.0 + math.log(cnt)) * self.src_idf.get(sw, self.default_src_idf)
            q_vec[sw] = w
            norm_sq += w * w
        inv_n = 1.0 / math.sqrt(max(1e-12, norm_sq))
        for sw in q_vec:
            q_vec[sw] *= inv_n

        scores: Dict[int, float] = collections.defaultdict(float)
        for sw, qw in q_vec.items():
            for idx in self.inv_index.get(sw, ()):
                scores[idx] += qw * self.support_tfidf[idx].get(sw, 0.0)
        if not scores:
            return []
        return sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]

    def bigram_log_prob(self, prev_w: str, next_w: str) -> float:
        """Smoothed log P(next_w | prev_w) scaled into roughly [-2.0, 0.0]."""
        unigram = (self.tgt_count.get(next_w, 0) + 0.5) / (
            self.total_tgt_tokens + 0.5 * (len(self.tgt_vocab) + 1)
        )
        tot = self.left_total.get(prev_w, 0)
        if tot == 0:
            lp = math.log(unigram)
        else:
            cnt = self.bigram_counts[prev_w].get(next_w, 0)
            # Dirichlet interpolation (alpha = 4.0)
            p = (cnt + 4.0 * unigram) / (tot + 4.0)
            lp = math.log(max(1e-9, p))
        return float(max(-12.0, lp) / 6.0)

    def skip_log_prob(self, w1: str, w3: str) -> float:
        """Smoothed log P(w3 | w1) at distance 2, scaled into roughly [-2.0, 0.0]."""
        unigram = (self.tgt_count.get(w3, 0) + 0.5) / (
            self.total_tgt_tokens + 0.5 * (len(self.tgt_vocab) + 1)
        )
        tot = self.skip_total.get(w1, 0)
        if tot == 0:
            lp = math.log(unigram)
        else:
            cnt = self.skip_counts[w1].get(w3, 0)
            p = (cnt + 6.0 * unigram) / (tot + 6.0)
            lp = math.log(max(1e-9, p))
        return float(max(-12.0, lp) / 6.0)

    def display_word(self, norm_tok: str) -> str:
        return self.tgt_display.get(norm_tok, norm_tok)

    def to_lean(self) -> LeanSupport:
        """Return compact LeanSupport tables without heavy TF-IDF or IBM1 dicts."""
        return LeanSupport(
            src_support_count=dict(self.src_support_count),
            tgt_vocab=set(self.tgt_vocab),
            tgt_count=dict(self.tgt_count),
            total_tgt_tokens=int(self.total_tgt_tokens),
            bigram_counts={k: dict(v) for k, v in self.bigram_counts.items()},
            left_total=dict(self.left_total),
            skip_counts={k: dict(v) for k, v in self.skip_counts.items()},
            skip_total=dict(self.skip_total),
            clause_skip_fwd={k: dict(v) for k, v in self.clause_skip_fwd.items()},
            clause_skip_rev={k: dict(v) for k, v in self.clause_skip_rev.items()},
        )


def compute_source_discourse_affinity(src_tokens: List[List[str]]) -> np.ndarray:
    """Compute [V, V] language-agnostic book-level source discourse affinity matrix."""
    v_count = len(src_tokens)
    if v_count == 0:
        return np.zeros((0, 0), dtype=np.float32)

    df: collections.Counter = collections.Counter()
    for toks in src_tokens:
        for w in set(toks):
            df[w] += 1

    vecs: List[Dict[str, float]] = []
    for toks in src_tokens:
        tf = collections.Counter(toks)
        vec: Dict[str, float] = {}
        nsq = 0.0
        for w, cnt in tf.items():
            idf = math.log((v_count + 1.0) / (df[w] + 1.0)) + 1.0
            val = (1.0 + math.log(cnt)) * idf
            vec[w] = val
            nsq += val * val
        inv_n = 1.0 / math.sqrt(max(1e-12, nsq))
        for w in vec:
            vec[w] *= inv_n
        vecs.append(vec)

    sim = np.zeros((v_count, v_count), dtype=np.float32)
    for i in range(v_count):
        vi = vecs[i]
        for j in range(i, v_count):
            cos = 0.0
            if len(vi) <= len(vecs[j]):
                for w, val in vi.items():
                    if w in vecs[j]:
                        cos += val * vecs[j][w]
            else:
                for w, val in vecs[j].items():
                    if w in vi:
                        cos += val * vi[w]
            prox = math.exp(-abs(i - j) / 4.0)
            val_ij = 0.65 * cos + 0.35 * prox
            sim[i, j] = val_ij
            sim[j, i] = val_ij
    return sim


def build_book_episode(
    support: SupportModel,
    book: str,
    vrefs: List[str],
    src_texts: List[str],
    tgt_texts: List[str],
    use_gold_lengths: bool = False,
    cand_pool_size: int = CAND_POOL_SIZE,
    max_slots: int = MAX_SLOTS,
) -> BookEpisode:
    """Construct a complete BookEpisode (candidate pools + static relational features)."""
    v_count = len(src_texts)
    s_tok_fn = getattr(support, "src_tokenizer", None)
    t_tok_fn = getattr(support, "tgt_tokenizer", None)
    src_tokens = [
        s_tok_fn.encode(s) if s_tok_fn is not None else tokenize(s, lowercase=True)
        for s in src_texts
    ]
    tgt_tokens: List[List[str]] = []
    tgt_surface: List[List[str]] = []
    for t in tgt_texts:
        if t_tok_fn is not None:
            tn, ts = t_tok_fn.encode_pairs(t)
        else:
            tn, ts = tokenize_pairs(t)
        tgt_tokens.append(tn)
        tgt_surface.append(ts)

    # Identify book-level recurring source content words (IDF above median or >=2.2, freq >=2 in book)
    book_src_df: collections.Counter = collections.Counter()
    for toks in src_tokens:
        for sw in set(toks):
            book_src_df[sw] += 1
    idf_vals = [
        support.src_idf.get(sw, support.default_src_idf)
        for toks in src_tokens
        for sw in toks
    ]
    idf_thresh = float(np.percentile(idf_vals, 35)) if idf_vals else 2.0
    recurring_src_words: Set[str] = {
        sw
        for sw, cnt in book_src_df.items()
        if cnt >= 2 and support.src_idf.get(sw, support.default_src_idf) >= idf_thresh
    }

    slot_lengths = np.zeros(v_count, dtype=np.int64)
    cand_pool: List[List[str]] = []
    cand_display: List[List[str]] = []
    slot_src_tok: List[List[str]] = []
    slot_is_content = np.zeros((v_count, max_slots), dtype=bool)
    static_feats = np.zeros((v_count, max_slots, cand_pool_size, F_STATIC), dtype=np.float32)
    cand_best_src_idx = np.full((v_count, cand_pool_size), -1, dtype=np.int32)
    cand_is_closed = np.zeros((v_count, cand_pool_size), dtype=bool)

    gold_labels: Optional[np.ndarray] = None
    is_true_oov: Optional[np.ndarray] = None
    if use_gold_lengths:
        gold_labels = np.full((v_count, max_slots), -1, dtype=np.int64)
        is_true_oov = np.zeros((v_count, max_slots), dtype=bool)

    for v in range(v_count):
        s_toks = src_tokens[v]
        t_toks = tgt_tokens[v]
        if use_gold_lengths:
            l_v = max(1, min(max_slots, len(t_toks)))
        else:
            l_v = max(2, min(max_slots, int(round(len(s_toks) * support.fertility))))
        slot_lengths[v] = l_v

        # Nearest neighbor retrieval from support D_L
        neighbors = support.retrieve_neighbors(s_toks, top_k=5)
        nbr_weights: collections.Counter = collections.Counter()
        total_nw = 0.0
        for n_idx, n_sim in neighbors:
            w_n = max(0.0, float(n_sim))
            total_nw += w_n
            for tw in set(support.tgt_sents[n_idx]):
                nbr_weights[tw] += w_n
        if total_nw > 1e-8:
            for tw in nbr_weights:
                nbr_weights[tw] /= total_nw

        # Build ranked candidate pool of size cand_pool_size strictly from D_L
        cand_scores: Dict[str, float] = collections.defaultdict(float)
        for sw in s_toks:
            s_idf = support.src_idf.get(sw, support.default_src_idf)
            for tw, p_st in support.t_s2t.get(sw, {}).items():
                cand_scores[tw] = max(cand_scores[tw], p_st * s_idf)
        for tw, nw in nbr_weights.items():
            cand_scores[tw] += 0.35 * nw
        for tw in support.closed_class_tokens[:16]:
            cand_scores.setdefault(tw, 0.01)

        ranked_cands = [w for w, _ in sorted(cand_scores.items(), key=lambda kv: -kv[1])]
        pool = ranked_cands[:cand_pool_size]
        while len(pool) < cand_pool_size:
            pool.append("")
        cand_pool.append(pool)
        cand_display.append([support.display_word(w) if w else "" for w in pool])
        cand_to_idx = {w: idx for idx, w in enumerate(pool) if w}

        for c_idx, tw in enumerate(pool):
            if not tw:
                continue
            cand_is_closed[v, c_idx] = tw in support.closed_class_set
            best_si = -1
            best_score = 0.0
            for s_pos, sw in enumerate(s_toks):
                p_st = support.t_s2t.get(sw, {}).get(tw, 0.0)
                if p_st > 0.0:
                    sc = p_st * support.src_idf.get(sw, support.default_src_idf)
                    if sc > best_score:
                        best_score = sc
                        best_si = s_pos
            cand_best_src_idx[v, c_idx] = best_si

        # Map each slot j to its primary aligned source token (monotonic projection)
        v_slot_src: List[str] = []
        ls = max(1, len(s_toks))
        for j in range(max_slots):
            if j < l_v and s_toks:
                rel_j = j / max(1, l_v - 1) if l_v > 1 else 0.5
                s_idx = min(ls - 1, int(round(rel_j * (ls - 1))))
                # Pick highest-IBM1-support or monotonic source token in a small window
                sw_mono = s_toks[s_idx]
                v_slot_src.append(sw_mono)
                if sw_mono in recurring_src_words:
                    slot_is_content[v, j] = True
            else:
                v_slot_src.append("")
        slot_src_tok.append(v_slot_src)

        # Populate static features [l_v, C, 12]
        for j in range(l_v):
            rel_j = j / max(1, l_v - 1) if l_v > 1 else 0.5
            sw_local = v_slot_src[j]
            local_map = support.t_s2t.get(sw_local, {}) if sw_local else {}

            for c_idx, tw in enumerate(pool):
                if not tw:
                    continue
                f0 = local_map.get(tw, 0.0)
                max_s2t = 0.0
                sum_s2t = 0.0
                best_sw = sw_local
                best_pos_score = 0.0
                best_idf = support.src_idf.get(sw_local, support.default_src_idf) if sw_local else 0.0
                best_sup_cnt = support.src_support_count.get(sw_local, 0) if sw_local else 0

                t2s_map = support.t_t2s.get(tw, {})
                max_t2s = 0.0

                for s_pos, sw in enumerate(s_toks):
                    p_st = support.t_s2t.get(sw, {}).get(tw, 0.0)
                    sum_s2t += p_st
                    p_ts = t2s_map.get(sw, 0.0)
                    if p_ts > max_t2s:
                        max_t2s = p_ts

                    exp_pos = support.src_rel_pos.get(
                        sw, s_pos / max(1, ls - 1) if ls > 1 else 0.5
                    )
                    pos_sim = math.exp(-((rel_j - exp_pos) ** 2) / 0.08)

                    if p_st > max_s2t:
                        max_s2t = p_st
                        best_sw = sw
                        best_pos_score = pos_sim
                        best_idf = support.src_idf.get(sw, support.default_src_idf)
                        best_sup_cnt = support.src_support_count.get(sw, 0)

                if max_s2t == 0.0 and sw_local:
                    best_pos_score = math.exp(
                        -((rel_j - (min(ls - 1, int(round(rel_j * (ls - 1)))) / max(1, ls - 1) if ls > 1 else 0.5)) ** 2)
                        / 0.08
                    )

                mean_s2t = sum_s2t / ls
                f5 = best_idf / 10.0
                f6 = math.log1p(best_sup_cnt) / 8.0
                f7 = math.log1p(support.tgt_count.get(tw, 0)) / 10.0
                f8 = support.tgt_zipf_rank.get(tw, 0.0)
                f9 = 1.0 if tw in support.closed_class_set else 0.0
                f10 = float(nbr_weights.get(tw, 0.0))
                f11 = 1.0

                static_feats[v, j, c_idx, 0] = f0
                static_feats[v, j, c_idx, 1] = max_s2t
                static_feats[v, j, c_idx, 2] = mean_s2t
                static_feats[v, j, c_idx, 3] = max_t2s
                static_feats[v, j, c_idx, 4] = best_pos_score
                static_feats[v, j, c_idx, 5] = f5
                static_feats[v, j, c_idx, 6] = f6
                static_feats[v, j, c_idx, 7] = f7
                static_feats[v, j, c_idx, 8] = f8
                static_feats[v, j, c_idx, 9] = f9
                static_feats[v, j, c_idx, 10] = f10
                static_feats[v, j, c_idx, 11] = f11

            # Gold labels (when building training or eval episode with references)
            if use_gold_lengths and gold_labels is not None and is_true_oov is not None:
                if j < len(t_toks):
                    gtw = t_toks[j]
                    is_true_oov[v, j] = gtw not in support.tgt_vocab
                    gold_labels[v, j] = cand_to_idx.get(gtw, BLANK_IDX)

    a_src = compute_source_discourse_affinity(src_tokens)

    return BookEpisode(
        book=book,
        vrefs=vrefs,
        src_texts=src_texts,
        tgt_texts=tgt_texts,
        src_tokens=src_tokens,
        tgt_tokens=tgt_tokens,
        tgt_surface=tgt_surface,
        slot_lengths=slot_lengths,
        cand_pool=cand_pool,
        cand_display=cand_display,
        slot_src_tok=slot_src_tok,
        slot_is_content=slot_is_content,
        recurring_src_words=recurring_src_words,
        a_src=a_src,
        static_feats=static_feats,
        gold_labels=gold_labels,
        is_true_oov=is_true_oov,
        cand_best_src_idx=cand_best_src_idx,
        cand_is_closed=cand_is_closed,
        tgt_tokenizer=t_tok_fn,
    )


def compute_dynamic_features(
    support: SupportModel | LeanSupport,
    episode: BookEpisode,
    state: np.ndarray,
) -> np.ndarray:
    """Compute [V, L, C, 8] live dynamic features from current book state.

    Channels 0..5: left_bigram, right_bigram, skip_bigram, repeat_penalty,
                   book_term_consensus, book_term_conflict
    Channel 6:     verse_cand_usage (other slots in same verse using exact candidate c)
    Channel 7:     verse_src_already_covered (other slots in same verse covering c's source word)
    """
    v_count, max_slots, c_size, _ = episode.static_feats.shape
    dyn = np.zeros((v_count, max_slots, c_size, F_DYN), dtype=np.float32)

    cur_words: List[List[Optional[str]]] = []
    src_to_verse_words: Dict[str, Dict[str, Set[int]]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )
    src_total_verses: Dict[str, Set[int]] = collections.defaultdict(set)

    cand_best_src = episode.cand_best_src_idx
    cand_closed = episode.cand_is_closed

    verse_cand_counts: List[Dict[int, int]] = []
    verse_src_counts: List[Dict[int, int]] = []

    for v in range(v_count):
        l_v = int(episode.slot_lengths[v])
        row: List[Optional[str]] = [None] * max_slots
        vc_cnt: Dict[int, int] = collections.defaultdict(int)
        vs_cnt: Dict[int, int] = collections.defaultdict(int)
        for j in range(l_v):
            idx = int(state[v, j])
            if 0 <= idx < c_size:
                w = episode.cand_pool[v][idx]
                if w:
                    row[j] = w
                    vc_cnt[idx] += 1
                    if cand_best_src is not None and cand_closed is not None:
                        si = int(cand_best_src[v, idx])
                        if si >= 0 and not cand_closed[v, idx]:
                            vs_cnt[si] += 1
                    if episode.slot_is_content[v, j]:
                        sw = episode.slot_src_tok[v][j]
                        if sw:
                            src_to_verse_words[sw][w].add(v)
                            src_total_verses[sw].add(v)
        cur_words.append(row)
        verse_cand_counts.append(vc_cnt)
        verse_src_counts.append(vs_cnt)

    bi_cache: Dict[Tuple[str, str], float] = {}
    sk_cache: Dict[Tuple[str, str], float] = {}

    def get_bi(a: str, b: str) -> float:
        key = (a, b)
        val = bi_cache.get(key)
        if val is None:
            val = support.bigram_log_prob(a, b)
            bi_cache[key] = val
        return val

    def get_sk(a: str, b: str) -> float:
        key = (a, b)
        val = sk_cache.get(key)
        if val is None:
            val = support.skip_log_prob(a, b)
            sk_cache[key] = val
        return val

    for v in range(v_count):
        l_v = int(episode.slot_lengths[v])
        pool = episode.cand_pool[v]
        row = cur_words[v]
        vc_cnt = verse_cand_counts[v]
        vs_cnt = verse_src_counts[v]
        for j in range(l_v):
            cur_idx = int(state[v, j])
            cur_si = (
                int(cand_best_src[v, cur_idx])
                if (0 <= cur_idx < c_size and cand_best_src is not None and cand_closed is not None and not cand_closed[v, cur_idx])
                else -1
            )

            left1 = BOS_TOK if j == 0 else row[j - 1]
            right1 = EOS_TOK if j == l_v - 1 else row[j + 1]
            left2 = BOS_TOK if j == 1 else (row[j - 2] if j >= 2 else None)
            right2 = EOS_TOK if j == l_v - 2 else (row[j + 2] if j + 2 < l_v else None)

            is_cont = bool(episode.slot_is_content[v, j])
            sw = episode.slot_src_tok[v][j] if is_cont else ""
            other_total = 0
            if sw and sw in src_total_verses:
                vset = src_total_verses[sw]
                other_total = len(vset) - (1 if v in vset else 0)
            word_vsets = src_to_verse_words.get(sw, {}) if other_total > 0 else {}

            for c_idx, tw in enumerate(pool):
                if not tw:
                    continue
                if left1 is not None:
                    dyn[v, j, c_idx, 0] = get_bi(left1, tw)
                if right1 is not None:
                    dyn[v, j, c_idx, 1] = get_bi(tw, right1)

                sk_sum = 0.0
                sk_n = 0
                if left2 is not None:
                    sk_sum += get_sk(left2, tw)
                    sk_n += 1
                if right2 is not None:
                    sk_sum += get_sk(tw, right2)
                    sk_n += 1
                if sk_n > 0:
                    dyn[v, j, c_idx, 2] = sk_sum / sk_n

                # Coupled clause-level skip-frame boost (T2 discontinuous frames)
                other_used = vc_cnt.get(c_idx, 0) - (1 if cur_idx == c_idx else 0)
                if other_used < 2 and (getattr(support, "clause_skip_fwd", None) or getattr(support, "clause_skip_rev", None)):
                    frame_boost = 0.0
                    c_rev = support.clause_skip_rev.get(tw)
                    if c_rev:
                        for lk in range(max(0, j - 6), max(0, j - 1)):
                            lw_tok = row[lk]
                            if lw_tok and lw_tok in c_rev:
                                frame_boost = max(frame_boost, min(2.0, c_rev[lw_tok]))
                    c_fwd = support.clause_skip_fwd.get(tw)
                    if c_fwd:
                        for rk in range(min(l_v, j + 2), min(l_v, j + 7)):
                            rw_tok = row[rk]
                            if rw_tok and rw_tok in c_fwd:
                                frame_boost = max(frame_boost, min(2.0, c_fwd[rw_tok]))
                    if frame_boost > 0.0:
                        dyn[v, j, c_idx, 2] += 0.10 * frame_boost

                if tw == left1 or tw == right1:
                    dyn[v, j, c_idx, 3] = 1.0

                if other_total > 0:
                    w_vset = word_vsets.get(tw)
                    if w_vset:
                        cnt_other = len(w_vset) - (1 if v in w_vset else 0)
                    else:
                        cnt_other = 0
                    cons = cnt_other / float(other_total)
                    dyn[v, j, c_idx, 4] = cons
                    dyn[v, j, c_idx, 5] = 1.0 - cons

                # Channel 6: in-verse candidate repetition across non-adjacent slots
                c_used = vc_cnt.get(c_idx, 0) - (1 if cur_idx == c_idx else 0)
                if c_used > 0:
                    scale = 0.35 if (cand_closed is not None and cand_closed[v, c_idx]) else 1.0
                    dyn[v, j, c_idx, 6] = min(3, c_used) / 3.0 * scale

                # Channel 7: in-verse source concept already covered by another slot
                if cand_best_src is not None and cand_closed is not None and not cand_closed[v, c_idx]:
                    si = int(cand_best_src[v, c_idx])
                    if si >= 0:
                        s_used = vs_cnt.get(si, 0) - (1 if cur_si == si else 0)
                        if s_used > 0:
                            dyn[v, j, c_idx, 7] = 1.0

    return dyn


def render_verse_tokens(
    episode: BookEpisode,
    state_v: np.ndarray,
    v: int,
) -> Tuple[List[str], List[str], List[bool]]:
    """Render verse v into (clean_tokens, blank_annotated_tokens, is_blank_mask)."""
    l_v = int(episode.slot_lengths[v])
    clean_toks: List[str] = []
    annot_toks: List[str] = []
    blank_flags: List[bool] = []
    pool_disp = episode.cand_display[v]
    c_size = len(pool_disp)

    for j in range(l_v):
        idx = int(state_v[j])
        if 0 <= idx < c_size and pool_disp[idx]:
            w = pool_disp[idx]
            clean_toks.append(w)
            annot_toks.append(w)
            blank_flags.append(False)
        else:
            sw = episode.slot_src_tok[v][j] or "gap"
            annot_toks.append(f"[___:{sw}]")
            blank_flags.append(True)
    return clean_toks, annot_toks, blank_flags


def render_book_drafts(
    episode: BookEpisode,
    state: np.ndarray,
) -> Tuple[List[str], List[str]]:
    """Return (clean_drafts_for_scoring, blank_annotated_drafts) for all verses."""
    clean_lines: List[str] = []
    annot_lines: List[str] = []
    t_tok = getattr(episode, "tgt_tokenizer", None)
    for v in range(len(episode.src_texts)):
        c_toks, a_toks, _ = render_verse_tokens(episode, state[v], v)
        if t_tok is not None:
            clean_lines.append(t_tok.detokenize(a_toks, strip_blanks=True))
            annot_lines.append(t_tok.detokenize(a_toks, strip_blanks=False))
        else:
            clean_lines.append(" ".join(c_toks) if c_toks else "...")
            annot_lines.append(" ".join(a_toks))
    return clean_lines, annot_lines
