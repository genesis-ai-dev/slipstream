"""constrained_translation.fast_macro_decoder — Ultra-fast batched GPU macro decoder.

Compiles ``TokenTrie`` boundary & internal constraints onto GPU tensors once per
language/verse, then decodes an entire book/chapter batch (e.g. ``B=25`` verses)
in parallel with left-padded prompt prefill and ragged-KV hole masking:

  - ``M0`` / ``unconstrained``: Batched ``[B, 1]`` greedy decoding.
  - ``M1`` / ``trie_batched``: Batched ``[B, 1]`` constrained greedy using GPU masks.
  - ``M2`` / ``fast_forward_batched``: Batched ``[B, K]`` forced-chain jumps
    (lossless: mathematically identical to ``M1``).
  - ``M3a`` / ``macro_spec_batched``: Batched ``[B, K]`` lossless macro-speculation
    over active ``priority_macros`` (Stack B term locks / slot picks), SFL
    skip-grams, example n-grams, corpus n-grams, and trie forced chains
    (lossless: mathematically identical to ``M1``).
  - ``M3b`` / ``macro_beam_repfix``: Complete-unit joint-probability beam search
    with consecutive-macro repetition penalty (breaks BPE / function-word loops).
"""

from __future__ import annotations

import collections
import copy
import inspect
import time
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from constrained_translation.macro_speculator import (
    MacroDecodeResult,
    MacroSpeculativeDecoder,
    MacroUnitIndex,
    TokenTrie,
    _TrieCursor,
    _decode_clean,
    _encode_clean,
    _surface_words,
    char_4gram_jaccard,
)


MODE_ALIASES: dict[str, str] = {
    "M0": "M0",
    "A_M0": "M0",
    "unconstrained": "M0",
    "M1": "M1",
    "A_M1": "M1",
    "trie_batched": "M1",
    "trie_token": "M1",
    "M2": "M2",
    "A_M2": "M2",
    "fast_forward_batched": "M2",
    "trie_fast_forward": "M2",
    "M3a": "M3a",
    "A_M3a": "M3a",
    "macro_spec_batched": "M3a",
    "macro_spec_lossless": "M3a",
    "M3b": "M3b",
    "A_M3b": "M3b",
    "macro_beam_repfix": "M3b",
    "macro_beam_prob": "M3b",
}


def _normalize_mode(mode: str) -> str:
    norm = MODE_ALIASES.get(mode)
    if norm is None:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(MODE_ALIASES)}")
    return norm


def _model_prefers_cache_kw(model: Any) -> bool:
    cached = getattr(model, "_fast_macro_prefers_cache_kw", None)
    if cached is not None:
        return bool(cached)
    try:
        sig = inspect.signature(model.forward)
        res = "cache" in sig.parameters
    except Exception:
        res = False
    try:
        setattr(model, "_fast_macro_prefers_cache_kw", res)
    except Exception:
        pass
    return res


def _model_supports_logits_to_keep(model: Any) -> bool:
    cached = getattr(model, "_fast_macro_supports_logits_to_keep", None)
    if cached is not None:
        return bool(cached)
    try:
        sig = inspect.signature(model.forward)
        res = "logits_to_keep" in sig.parameters
    except Exception:
        res = False
    try:
        setattr(model, "_fast_macro_supports_logits_to_keep", res)
    except Exception:
        pass
    return res


def _forward_cached(
    model: Any,
    *,
    input_ids: Any,
    attention_mask: Any,
    position_ids: Optional[Any] = None,
    cache: Any = None,
    logits_to_keep: Optional[int] = None,
) -> Any:
    """Invoke causal LM forward pass using whichever KV cache kwarg it supports."""
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": True,
    }
    if position_ids is not None:
        kwargs["position_ids"] = position_ids
    if cache is not None:
        if _model_prefers_cache_kw(model):
            kwargs["cache"] = cache
        else:
            kwargs["past_key_values"] = cache
    if logits_to_keep is not None and _model_supports_logits_to_keep(model):
        kwargs["logits_to_keep"] = logits_to_keep
    return model(**kwargs)


def _extract_cache(out: Any) -> Any:
    c = getattr(out, "past_key_values", None)
    if c is None:
        c = getattr(out, "cache", None)
    return c


def _compact_cache(cache: Any, keep_indices: Sequence[int]) -> tuple[Any, bool]:
    """Compact KV/recurrent cache tensors along batch dim 0 to *keep_indices*.

    Returns ``(new_cache, True)`` on success or ``(cache, False)`` if the cache
    format is unsupported so callers can safely skip compaction.
    """
    if cache is None:
        return None, False
    import torch

    if isinstance(cache, tuple) and cache and all(isinstance(x, torch.Tensor) for x in cache):
        idx_t = torch.tensor(list(keep_indices), dtype=torch.long, device=cache[0].device)
        return tuple(x.index_select(0, idx_t) for x in cache), True

    if hasattr(cache, "layers") and cache.layers:
        new_cache = copy.copy(cache)
        new_layers = []
        any_tensor = False
        idx_cache: dict[Any, Any] = {}
        for layer in cache.layers:
            nl = copy.copy(layer)
            for attr in ("keys", "values", "conv_states", "recurrent_states"):
                val = getattr(layer, attr, None)
                if isinstance(val, torch.Tensor) and val.dim() >= 1:
                    any_tensor = True
                    dev = val.device
                    if dev not in idx_cache:
                        idx_cache[dev] = torch.tensor(list(keep_indices), dtype=torch.long, device=dev)
                    setattr(nl, attr, val.index_select(0, idx_cache[dev]))
            new_layers.append(nl)
        if not any_tensor:
            return cache, False
        new_cache.layers = new_layers
        return new_cache, True

    return cache, False


def _trim_triple_cycle(
    tokens: list[int],
    min_span: int = 2,
    max_span: int = 28,
) -> tuple[bool, int]:
    """Detect ``S + S + S`` consecutive token cycles and return ``(True, trimmed_len)``."""
    n = len(tokens)
    max_l = min(max_span, n // 3)
    for span in range(min_span, max_l + 1):
        if (
            tokens[-span:] == tokens[-2 * span : -span]
            and tokens[-span:] == tokens[-3 * span : -2 * span]
        ):
            return True, n - 2 * span
    return False, n


def _trim_to_last_word_boundary(tokens: list[int], index: MacroUnitIndex) -> list[int]:
    """Ensure constrained output ends cleanly at a completed word/unit boundary."""
    if not tokens:
        return tokens
    cur = _TrieCursor(
        active_trie=index.trie_any,
        node_id=0,
        at_space_boundary=True,
        tokens_emitted=0,
    )
    last_good = 0
    for pos, tid in enumerate(tokens, start=1):
        nxt = cur.step(tid, index)
        if nxt is None:
            break
        cur = nxt
        if cur.node_id == 0 or cur.active_trie.nodes[cur.node_id].is_end:
            last_good = pos
    if cur.node_id == 0 or cur.active_trie.nodes[cur.node_id].is_end:
        return tokens
    return tokens[:last_good] if last_good > 0 else tokens


class CompiledTrieGPU:
    """Pre-compiled GPU boundary bitmasks and fast child lookups for a ``TokenTrie``."""

    def __init__(
        self,
        trie: TokenTrie,
        *,
        vocab_size: int,
        eos_token_ids: frozenset[int],
        device: str,
    ) -> None:
        import torch

        self.trie = trie
        self.vocab_size = vocab_size
        self.device = device

        root_ids = [tid for tid in trie.nodes[0].children.keys() if 0 <= tid < vocab_size]
        eos_valid = [tid for tid in eos_token_ids if 0 <= tid < vocab_size]

        self.root_mask_no_eos = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        if root_ids:
            self.root_mask_no_eos[torch.tensor(root_ids, dtype=torch.long, device=device)] = True

        self.root_mask_with_eos = self.root_mask_no_eos.clone()
        if eos_valid:
            self.root_mask_with_eos[torch.tensor(eos_valid, dtype=torch.long, device=device)] = True

        # Store pure-Python child lists per node for fast sparse batch scatters.
        self.node_children: list[list[int]] = [
            [tid for tid in node.children.keys() if 0 <= tid < vocab_size]
            for node in trie.nodes
        ]
        self.node_is_end: list[bool] = [node.is_end for node in trie.nodes]
        self.node_ends_with_space: list[bool] = [node.ends_with_space for node in trie.nodes]


class CompiledIndexGPU:
    """Pair of compiled GPU tries (`trie_any`, `trie_after_word`) + EOS mask."""

    def __init__(
        self,
        index: MacroUnitIndex,
        *,
        vocab_size: int,
        device: str,
    ) -> None:
        self.index = index
        self.vocab_size = vocab_size
        self.device = device
        self.any_gpu = CompiledTrieGPU(
            index.trie_any,
            vocab_size=vocab_size,
            eos_token_ids=index.eos_token_ids,
            device=device,
        )
        if index.trie_after_word is index.trie_any:
            self.after_gpu = self.any_gpu
        else:
            self.after_gpu = CompiledTrieGPU(
                index.trie_after_word,
                vocab_size=vocab_size,
                eos_token_ids=index.eos_token_ids,
                device=device,
            )

    def compiled_trie(self, trie: TokenTrie) -> CompiledTrieGPU:
        return self.any_gpu if trie is self.index.trie_any else self.after_gpu

    def boundary_compiled_trie(self, at_space_boundary: bool) -> CompiledTrieGPU:
        if at_space_boundary or not self.index.require_spaces:
            return self.any_gpu
        return self.after_gpu

    def next_boundary_compiled_trie(self, active_trie: TokenTrie, node_id: int) -> CompiledTrieGPU:
        ct = self.compiled_trie(active_trie)
        if not self.index.require_spaces or ct.node_ends_with_space[node_id]:
            return self.any_gpu
        return self.after_gpu


@dataclass
class BatchedMacroDecodeResult:
    """Batch-level result + throughput telemetry."""

    mode: str
    results: list[MacroDecodeResult]
    wall_time_s: float
    prefill_time_s: float
    total_tokens: int
    gpu_forward_calls: int
    total_verse_passes: int
    aggregate_tok_per_s: float
    verses_per_s: float
    mean_tokens_per_pass: float
    effective_tokens_per_gpu_call: float


class FastBatchedMacroDecoder:
    """Batched GPU causal-LM decoder for ultra-fast constrained translation."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: str = "cpu",
        max_draft_len: int = 5,
        max_new_tokens: int = 160,
        beam_width: int = 4,
        repeat_macro_penalty: float = 1.5,
        length_alpha: float = 1.0,
        min_token_logp: float = -6.0,
        stop_on_ngram_loop: bool = True,
        compact_active_rows: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_draft_len = max(2, int(max_draft_len))
        self.max_new_tokens = int(max_new_tokens)
        self.beam_width = int(beam_width)
        self.repeat_macro_penalty = float(repeat_macro_penalty)
        self.length_alpha = float(length_alpha)
        self.min_token_logp = float(min_token_logp)
        self.stop_on_ngram_loop = bool(stop_on_ngram_loop)
        self.compact_active_rows = bool(compact_active_rows)
        self._compiled_cache: dict[tuple[Any, ...], CompiledIndexGPU] = {}

    def _get_compiled(self, index: MacroUnitIndex, vocab_size: int) -> CompiledIndexGPU:
        key = (
            id(index.trie_any),
            id(index.trie_after_word),
            index.eos_token_ids,
            index.require_spaces,
            vocab_size,
        )
        comp = self._compiled_cache.get(key)
        if comp is None:
            comp = CompiledIndexGPU(index, vocab_size=vocab_size, device=self.device)
            self._compiled_cache[key] = comp
        return comp

    def _constrained_argmax_subset(
        self,
        logits_sub: Any,
        cursors_sub: Sequence[_TrieCursor],
        compiled_sub: Sequence[CompiledIndexGPU],
        *,
        mask_buf: Optional[Any] = None,
    ) -> tuple[list[int], Any]:
        """Compute constrained argmax for a subset of batch rows in one GPU op."""
        import torch

        n_rows, vocab_size = logits_sub.shape
        if mask_buf is None or mask_buf.shape[0] < n_rows or mask_buf.shape[1] != vocab_size:
            mask_buf = torch.zeros((n_rows, vocab_size), dtype=torch.bool, device=self.device)
        else:
            mask_buf[:n_rows].zero_()

        scatter_rows: list[int] = []
        scatter_cols: list[int] = []

        for r_i, (cur, comp) in enumerate(zip(cursors_sub, compiled_sub)):
            if cur.node_id == 0:
                bt = comp.boundary_compiled_trie(cur.at_space_boundary)
                mask_buf[r_i].copy_(
                    bt.root_mask_with_eos if cur.tokens_emitted > 0 else bt.root_mask_no_eos
                )
            else:
                ct = comp.compiled_trie(cur.active_trie)
                if ct.node_is_end[cur.node_id]:
                    next_bt = comp.next_boundary_compiled_trie(cur.active_trie, cur.node_id)
                    mask_buf[r_i].copy_(next_bt.root_mask_with_eos)
                for tid in ct.node_children[cur.node_id]:
                    scatter_rows.append(r_i)
                    scatter_cols.append(tid)

        if scatter_rows:
            r_t = torch.tensor(scatter_rows, dtype=torch.long, device=self.device)
            c_t = torch.tensor(scatter_cols, dtype=torch.long, device=self.device)
            mask_buf[r_t, c_t] = True

        # Guard against dead-end trie states with a single GPU->CPU transfer.
        masked = logits_sub.masked_fill(~mask_buf[:n_rows], float("-inf"))
        max_vals, preds = masked.max(dim=-1)
        valid_preds = torch.where(torch.isfinite(max_vals), preds, -1)
        return [int(x) for x in valid_preds.tolist()], mask_buf

    def _prefill_batch(self, prompts: Sequence[str]) -> tuple[Any, Any, Any, list[int], int]:
        """Left-pad *prompts* and run one batched prefill pass."""
        import torch

        encoded = [list(_encode_clean(self.tokenizer, p)) for p in prompts]
        bsz = len(encoded)
        max_len = max((len(x) for x in encoded), default=1)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0) or 0
        pad_id = int(pad_id)

        ids_cpu: list[list[int]] = []
        mask_cpu: list[list[int]] = []
        pos_cpu: list[list[int]] = []
        prompt_lens: list[int] = []

        for ids in encoded:
            l_i = len(ids)
            prompt_lens.append(l_i)
            pad_n = max_len - l_i
            ids_cpu.append(([pad_id] * pad_n) + ids)
            mask_cpu.append(([0] * pad_n) + ([1] * l_i))
            pos_cpu.append(([0] * pad_n) + list(range(l_i)))

        input_ids = torch.tensor(ids_cpu, dtype=torch.long, device=self.device)
        attn_mask = torch.tensor(mask_cpu, dtype=torch.long, device=self.device)
        pos_ids = torch.tensor(pos_cpu, dtype=torch.long, device=self.device)

        out = _forward_cached(
            self.model,
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            cache=None,
            logits_to_keep=1,
        )
        cache = _extract_cache(out)
        first_logits = out.logits[:, -1, :].clone()
        del out
        return first_logits, cache, attn_mask, prompt_lens, max_len

    def _pick_lossless_draft_gpu(
        self,
        *,
        best_tid: int,
        cursor: _TrieCursor,
        index: MacroUnitIndex,
        recent_words: Sequence[str],
        max_len: int,
    ) -> tuple[tuple[int, ...], str]:
        """Select one multi-token proposal starting with *best_tid* for batched M3a."""
        if max_len < 2:
            return (best_tid,), "token"

        nxt_cursor = cursor.step(best_tid, index)
        if nxt_cursor is None:
            return (best_tid,), "token"

        at_unit_start = cursor.node_id == 0 or (
            cursor.node_id != 0
            and best_tid not in cursor.active_trie.nodes[cursor.node_id].children
        )

        if at_unit_start:
            # 0. Priority macros (Stack B book term locks / slot picks)
            for cand in index.priority_macros:
                if cand.token_ids[0] == best_tid and 2 <= len(cand.token_ids) <= max_len:
                    if cursor.is_valid_sequence(cand.token_ids, index):
                        return cand.token_ids, cand.kind

            # 1. Triggered SFL / example skip-grams
            for rw in reversed(recent_words[-4:]):
                for cand in index.skip_triggers.get(rw, ()):
                    if cand.token_ids[0] == best_tid and 2 <= len(cand.token_ids) <= max_len:
                        if cursor.is_valid_sequence(cand.token_ids, index):
                            return cand.token_ids, "skipgram"

            # 2. Example n-grams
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

        # 4. Deterministic forced chain inside trie node
        node = nxt_cursor.active_trie.nodes[nxt_cursor.node_id]
        if node.forced_chain:
            draft = (best_tid,) + node.forced_chain[: max_len - 1]
            if len(draft) >= 2:
                return draft, "forced_chain"

        # 5. Best word completion inside trie node
        if node.best_completion and 1 + len(node.best_completion) <= max_len:
            draft = (best_tid,) + node.best_completion[: max_len - 1]
            if len(draft) >= 2 and cursor.is_valid_sequence(draft, index):
                return draft, "word"

        return (best_tid,), "token"

    def _finalize_verse_results(
        self,
        *,
        norm_mode: str,
        generated_list: list[list[int]],
        verse_passes: list[int],
        accepts_list: list[collections.Counter[str]],
        macro_indices: Sequence[MacroUnitIndex],
        retrieved_examples_per_verse: Optional[Sequence[Sequence[str]]],
        wall_time_s: float,
        prefill_time_s: float,
        gpu_forward_calls: int,
    ) -> BatchedMacroDecodeResult:
        results: list[MacroDecodeResult] = []
        n_verses = len(generated_list)
        per_verse_ms = (wall_time_s * 1000.0) / max(1, n_verses)

        for i in range(n_verses):
            gen_ids = generated_list[i]
            idx = macro_indices[i]
            text = _decode_clean(self.tokenizer, gen_ids).strip()
            words_out = _surface_words(text)
            oov_rate = (
                sum(1 for w in words_out if w not in idx.attested_vocab) / len(words_out)
                if words_out
                else 0.0
            )
            ret_texts = (
                retrieved_examples_per_verse[i]
                if retrieved_examples_per_verse is not None
                else ()
            )
            max_jac = max(
                (char_4gram_jaccard(text, ex_t) for ex_t in ret_texts),
                default=0.0,
            )
            n_gen = len(gen_ids)
            p_v = verse_passes[i]
            results.append(
                MacroDecodeResult(
                    mode=norm_mode,
                    text=text,
                    token_ids=gen_ids,
                    forward_passes=p_v,
                    tokens_generated=n_gen,
                    tokens_per_pass=(n_gen / p_v) if p_v > 0 else 0.0,
                    latency_ms=per_verse_ms,
                    macro_accepts_by_type=dict(accepts_list[i]),
                    oov_word_rate=oov_rate,
                    max_example_char4_jaccard=max_jac,
                )
            )

        total_tokens = sum(r.tokens_generated for r in results)
        total_v_passes = sum(r.forward_passes for r in results)
        return BatchedMacroDecodeResult(
            mode=norm_mode,
            results=results,
            wall_time_s=wall_time_s,
            prefill_time_s=prefill_time_s,
            total_tokens=total_tokens,
            gpu_forward_calls=gpu_forward_calls,
            total_verse_passes=total_v_passes,
            aggregate_tok_per_s=(total_tokens / wall_time_s) if wall_time_s > 0 else 0.0,
            verses_per_s=(n_verses / wall_time_s) if wall_time_s > 0 else 0.0,
            mean_tokens_per_pass=(total_tokens / total_v_passes) if total_v_passes > 0 else 0.0,
            effective_tokens_per_gpu_call=(
                total_tokens / gpu_forward_calls if gpu_forward_calls > 0 else 0.0
            ),
        )

    def decode_batch(
        self,
        prompts: Sequence[str],
        macro_indices: Sequence[MacroUnitIndex],
        *,
        mode: str = "M3a",
        max_tokens: Optional[int] = None,
        retrieved_examples_per_verse: Optional[Sequence[Sequence[str]]] = None,
        batch_size: Optional[int] = None,
    ) -> BatchedMacroDecodeResult:
        """Decode a batch of prompts simultaneously under *mode*."""
        import torch

        if len(prompts) != len(macro_indices):
            raise ValueError("prompts and macro_indices must have identical length")
        if not prompts:
            return BatchedMacroDecodeResult(
                mode=_normalize_mode(mode),
                results=[],
                wall_time_s=0.0,
                prefill_time_s=0.0,
                total_tokens=0,
                gpu_forward_calls=0,
                total_verse_passes=0,
                aggregate_tok_per_s=0.0,
                verses_per_s=0.0,
                mean_tokens_per_pass=0.0,
                effective_tokens_per_gpu_call=0.0,
            )

        norm_mode = _normalize_mode(mode)
        max_new = int(max_tokens if max_tokens is not None else self.max_new_tokens)

        if (
            batch_size is not None
            and batch_size > 0
            and len(prompts) > batch_size
            and norm_mode != "M3b"
        ):
            chunk_results: list[MacroDecodeResult] = []
            tot_wall = 0.0
            tot_pre = 0.0
            tot_toks = 0
            tot_gpu = 0
            tot_vp = 0
            for start in range(0, len(prompts), batch_size):
                end = min(len(prompts), start + batch_size)
                ret_slice = (
                    retrieved_examples_per_verse[start:end]
                    if retrieved_examples_per_verse is not None
                    else None
                )
                sub = self.decode_batch(
                    prompts[start:end],
                    macro_indices[start:end],
                    mode=norm_mode,
                    max_tokens=max_new,
                    retrieved_examples_per_verse=ret_slice,
                    batch_size=None,
                )
                chunk_results.extend(sub.results)
                tot_wall += sub.wall_time_s
                tot_pre += sub.prefill_time_s
                tot_toks += sub.total_tokens
                tot_gpu += sub.gpu_forward_calls
                tot_vp += sub.total_verse_passes
            return BatchedMacroDecodeResult(
                mode=norm_mode,
                results=chunk_results,
                wall_time_s=tot_wall,
                prefill_time_s=tot_pre,
                total_tokens=tot_toks,
                gpu_forward_calls=tot_gpu,
                total_verse_passes=tot_vp,
                aggregate_tok_per_s=(tot_toks / tot_wall) if tot_wall > 0 else 0.0,
                verses_per_s=(len(chunk_results) / tot_wall) if tot_wall > 0 else 0.0,
                mean_tokens_per_pass=(tot_toks / tot_vp) if tot_vp > 0 else 0.0,
                effective_tokens_per_gpu_call=(tot_toks / tot_gpu) if tot_gpu > 0 else 0.0,
            )

        if norm_mode == "M3b":
            return self._decode_batch_m3b(
                prompts=prompts,
                macro_indices=macro_indices,
                max_new=max_new,
                retrieved_examples_per_verse=retrieved_examples_per_verse,
            )

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        bsz = len(prompts)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0) or 0
        pad_id = int(pad_id)

        generated: list[list[int]] = [[] for _ in range(bsz)]
        verse_passes: list[int] = [1 for _ in range(bsz)]  # count prefill as pass 1
        accepts: list[collections.Counter[str]] = [collections.Counter() for _ in range(bsz)]
        active: list[bool] = [True for _ in range(bsz)]
        gpu_calls = 0

        with torch.no_grad():
            t_pre = time.perf_counter()
            next_logits, cache, attn_mask, row_pos, _ = self._prefill_batch(prompts)
            gpu_calls += 1
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            prefill_time_s = time.perf_counter() - t_pre

            vocab_size = int(next_logits.shape[-1])
            compiled_all = [self._get_compiled(idx, vocab_size) for idx in macro_indices]
            cursors = [
                _TrieCursor(
                    active_trie=idx.trie_any,
                    node_id=0,
                    at_space_boundary=True,
                    tokens_emitted=0,
                )
                for idx in macro_indices
            ]
            slot_to_orig = list(range(bsz))
            cur_bsz = bsz

            if norm_mode == "M0":
                # ── Batched [B, 1] unconstrained greedy ───────────────────
                while any(active):
                    if self.compact_active_rows and cur_bsz >= 4:
                        live = [s for s in range(cur_bsz) if active[s]]
                        if 0 < len(live) <= cur_bsz // 2:
                            new_c, compacted = _compact_cache(cache, live)
                            if compacted:
                                keep_t = torch.tensor(live, dtype=torch.long, device=self.device)
                                cache = new_c
                                attn_mask = attn_mask.index_select(0, keep_t)
                                next_logits = next_logits.index_select(0, keep_t)
                                row_pos = [row_pos[s] for s in live]
                                cursors = [cursors[s] for s in live]
                                compiled_all = [compiled_all[s] for s in live]
                                slot_to_orig = [slot_to_orig[s] for s in live]
                                active = [True] * len(live)
                                cur_bsz = len(live)

                    preds = next_logits.argmax(dim=-1).tolist()
                    need_step = False
                    step_ids_cpu: list[list[int]] = []
                    step_mask_cpu: list[list[int]] = []
                    step_pos_cpu: list[list[int]] = []

                    for s in range(cur_bsz):
                        orig_i = slot_to_orig[s]
                        if not active[s]:
                            step_ids_cpu.append([pad_id])
                            step_mask_cpu.append([0])
                            step_pos_cpu.append([row_pos[s]])
                            continue
                        tid = int(preds[s])
                        if tid in macro_indices[orig_i].eos_token_ids or len(generated[orig_i]) >= max_new:
                            active[s] = False
                            step_ids_cpu.append([pad_id])
                            step_mask_cpu.append([0])
                            step_pos_cpu.append([row_pos[s]])
                            continue
                        generated[orig_i].append(tid)
                        accepts[orig_i]["token"] += 1
                        if self.stop_on_ngram_loop:
                            hit_cyc, trim_n = _trim_triple_cycle(generated[orig_i])
                            if hit_cyc:
                                del generated[orig_i][trim_n:]
                                active[s] = False
                        if not active[s] or len(generated[orig_i]) >= max_new:
                            active[s] = False
                            step_ids_cpu.append([pad_id])
                            step_mask_cpu.append([0])
                            step_pos_cpu.append([row_pos[s]])
                        else:
                            step_ids_cpu.append([tid])
                            step_mask_cpu.append([1])
                            step_pos_cpu.append([row_pos[s]])
                            row_pos[s] += 1
                            need_step = True

                    if not need_step:
                        break
                    step_ids = torch.tensor(step_ids_cpu, dtype=torch.long, device=self.device)
                    step_mask_col = torch.tensor(step_mask_cpu, dtype=torch.long, device=self.device)
                    step_pos = torch.tensor(step_pos_cpu, dtype=torch.long, device=self.device)
                    attn_mask = torch.cat([attn_mask, step_mask_col], dim=1)
                    out = _forward_cached(
                        self.model,
                        input_ids=step_ids,
                        attention_mask=attn_mask,
                        position_ids=step_pos,
                        cache=cache,
                    )
                    cache = _extract_cache(out)
                    next_logits = out.logits[:, 0, :]
                    gpu_calls += 1
                    for s in range(cur_bsz):
                        if active[s]:
                            verse_passes[slot_to_orig[s]] += 1

            elif norm_mode == "M1":
                # ── Batched [B, 1] constrained greedy ─────────────────────
                mask_buf = torch.zeros((bsz, vocab_size), dtype=torch.bool, device=self.device)

                while any(active):
                    if self.compact_active_rows and cur_bsz >= 4:
                        live = [s for s in range(cur_bsz) if active[s]]
                        if 0 < len(live) <= cur_bsz // 2:
                            new_c, compacted = _compact_cache(cache, live)
                            if compacted:
                                keep_t = torch.tensor(live, dtype=torch.long, device=self.device)
                                cache = new_c
                                attn_mask = attn_mask.index_select(0, keep_t)
                                next_logits = next_logits.index_select(0, keep_t)
                                row_pos = [row_pos[s] for s in live]
                                cursors = [cursors[s] for s in live]
                                compiled_all = [compiled_all[s] for s in live]
                                slot_to_orig = [slot_to_orig[s] for s in live]
                                active = [True] * len(live)
                                cur_bsz = len(live)

                    act_slots = [s for s in range(cur_bsz) if active[s]]
                    if not act_slots:
                        break
                    row_idx_t = torch.tensor(act_slots, dtype=torch.long, device=self.device)
                    preds, mask_buf = self._constrained_argmax_subset(
                        next_logits[row_idx_t],
                        [cursors[s] for s in act_slots],
                        [compiled_all[s] for s in act_slots],
                        mask_buf=mask_buf,
                    )

                    need_step = False
                    pred_map = dict(zip(act_slots, preds))
                    step_ids_cpu = []
                    step_mask_cpu = []
                    step_pos_cpu = []
                    for s in range(cur_bsz):
                        orig_i = slot_to_orig[s]
                        if not active[s]:
                            step_ids_cpu.append([pad_id])
                            step_mask_cpu.append([0])
                            step_pos_cpu.append([row_pos[s]])
                            continue
                        tid = pred_map[s]
                        if tid < 0 or tid in macro_indices[orig_i].eos_token_ids or len(generated[orig_i]) >= max_new:
                            active[s] = False
                            step_ids_cpu.append([pad_id])
                            step_mask_cpu.append([0])
                            step_pos_cpu.append([row_pos[s]])
                            continue
                        nxt_c = cursors[s].step(tid, macro_indices[orig_i])
                        if nxt_c is None:
                            active[s] = False
                            step_ids_cpu.append([pad_id])
                            step_mask_cpu.append([0])
                            step_pos_cpu.append([row_pos[s]])
                            continue
                        generated[orig_i].append(tid)
                        cursors[s] = nxt_c
                        accepts[orig_i]["token"] += 1
                        if self.stop_on_ngram_loop:
                            hit_cyc, trim_n = _trim_triple_cycle(generated[orig_i])
                            if hit_cyc:
                                del generated[orig_i][trim_n:]
                                active[s] = False
                        if not active[s] or len(generated[orig_i]) >= max_new:
                            active[s] = False
                            step_ids_cpu.append([pad_id])
                            step_mask_cpu.append([0])
                            step_pos_cpu.append([row_pos[s]])
                        else:
                            step_ids_cpu.append([tid])
                            step_mask_cpu.append([1])
                            step_pos_cpu.append([row_pos[s]])
                            row_pos[s] += 1
                            need_step = True

                    if not need_step:
                        break
                    step_ids = torch.tensor(step_ids_cpu, dtype=torch.long, device=self.device)
                    step_mask_col = torch.tensor(step_mask_cpu, dtype=torch.long, device=self.device)
                    step_pos = torch.tensor(step_pos_cpu, dtype=torch.long, device=self.device)
                    attn_mask = torch.cat([attn_mask, step_mask_col], dim=1)
                    out = _forward_cached(
                        self.model,
                        input_ids=step_ids,
                        attention_mask=attn_mask,
                        position_ids=step_pos,
                        cache=cache,
                    )
                    cache = _extract_cache(out)
                    next_logits = out.logits[:, 0, :]
                    gpu_calls += 1
                    for s in range(cur_bsz):
                        if active[s]:
                            verse_passes[slot_to_orig[s]] += 1

            elif norm_mode in ("M2", "M3a"):
                # ── Batched [B, K] forced-chain / lossless macro-speculation ──
                mask_buf = torch.zeros((bsz, vocab_size), dtype=torch.bool, device=self.device)
                next_tok_0: list[Optional[int]] = [None] * cur_bsz

                init_preds, mask_buf = self._constrained_argmax_subset(
                    next_logits,
                    cursors,
                    compiled_all,
                    mask_buf=mask_buf,
                )
                for s in range(cur_bsz):
                    orig_i = slot_to_orig[s]
                    tid = init_preds[s]
                    if tid < 0 or tid in macro_indices[orig_i].eos_token_ids or max_new <= 0:
                        active[s] = False
                    else:
                        next_tok_0[s] = tid

                while any(active):
                    if self.compact_active_rows and cur_bsz >= 4:
                        live = [s for s in range(cur_bsz) if active[s]]
                        if 0 < len(live) <= cur_bsz // 2:
                            new_c, compacted = _compact_cache(cache, live)
                            if compacted:
                                keep_t = torch.tensor(live, dtype=torch.long, device=self.device)
                                cache = new_c
                                attn_mask = attn_mask.index_select(0, keep_t)
                                row_pos = [row_pos[s] for s in live]
                                cursors = [cursors[s] for s in live]
                                compiled_all = [compiled_all[s] for s in live]
                                next_tok_0 = [next_tok_0[s] for s in live]
                                slot_to_orig = [slot_to_orig[s] for s in live]
                                active = [True] * len(live)
                                cur_bsz = len(live)

                    drafts: list[tuple[int, ...]] = [() for _ in range(cur_bsz)]
                    draft_kinds: list[str] = ["token" for _ in range(cur_bsz)]
                    k_step = 1

                    for s in range(cur_bsz):
                        if not active[s]:
                            continue
                        orig_i = slot_to_orig[s]
                        t0_tok = next_tok_0[s]
                        if t0_tok is None or t0_tok < 0 or t0_tok in macro_indices[orig_i].eos_token_ids:
                            active[s] = False
                            continue
                        rem = max_new - len(generated[orig_i])
                        if rem <= 0:
                            active[s] = False
                            continue
                        max_d = min(self.max_draft_len, rem)
                        if norm_mode == "M2":
                            nxt_c = cursors[s].step(t0_tok, macro_indices[orig_i])
                            if nxt_c is None:
                                active[s] = False
                                continue
                            chain = nxt_c.active_trie.nodes[nxt_c.node_id].forced_chain
                            step_toks = [t0_tok]
                            if chain and max_d > 1:
                                for ct in chain[: max_d - 1]:
                                    cn = nxt_c.step(ct, macro_indices[orig_i])
                                    if cn is None:
                                        break
                                    step_toks.append(ct)
                                    nxt_c = cn
                            drafts[s] = tuple(step_toks)
                            draft_kinds[s] = "forced_chain" if len(step_toks) > 1 else "token"
                        else:
                            if max_d > 1 and generated[orig_i]:
                                txt_tail = _decode_clean(self.tokenizer, generated[orig_i][-24:])
                                recent_w = _surface_words(txt_tail)[-6:]
                            else:
                                recent_w = []
                            draft_i, kind_i = self._pick_lossless_draft_gpu(
                                best_tid=t0_tok,
                                cursor=cursors[s],
                                index=macro_indices[orig_i],
                                recent_words=recent_w,
                                max_len=max_d,
                            )
                            drafts[s] = draft_i
                            draft_kinds[s] = kind_i

                        if len(drafts[s]) > k_step:
                            k_step = len(drafts[s])

                    act_slots = [s for s in range(cur_bsz) if active[s]]
                    if not act_slots:
                        break

                    all_terminal = all(
                        len(generated[slot_to_orig[s]]) + len(drafts[s]) >= max_new
                        for s in act_slots
                    )
                    if all_terminal and all(len(drafts[s]) == 1 for s in act_slots):
                        for s in act_slots:
                            orig_i = slot_to_orig[s]
                            t0_tok = drafts[s][0]
                            nxt_c = cursors[s].step(t0_tok, macro_indices[orig_i])
                            if nxt_c is not None:
                                generated[orig_i].append(t0_tok)
                                cursors[s] = nxt_c
                                accepts[orig_i]["token"] += 1
                            if self.stop_on_ngram_loop:
                                hit_cyc, trim_n = _trim_triple_cycle(generated[orig_i])
                                if hit_cyc:
                                    del generated[orig_i][trim_n:]
                            active[s] = False
                        break

                    # Build padded [cur_bsz, k_step] step batch on CPU in one pass (zero CUDA syncs)
                    step_ids_cpu = []
                    step_mask_cpu = []
                    step_pos_cpu = []
                    for s in range(cur_bsz):
                        if not active[s]:
                            step_ids_cpu.append([pad_id] * k_step)
                            step_mask_cpu.append([0] * k_step)
                            step_pos_cpu.append([row_pos[s]] * k_step)
                            continue
                        d_i = list(drafts[s])
                        m_i = len(d_i)
                        pad_n = k_step - m_i
                        step_ids_cpu.append(d_i + [pad_id] * pad_n)
                        step_mask_cpu.append(([1] * m_i) + ([0] * pad_n))
                        base_p = row_pos[s]
                        step_pos_cpu.append(
                            [base_p + (k if k < m_i else m_i - 1) for k in range(k_step)]
                        )

                    step_ids = torch.tensor(step_ids_cpu, dtype=torch.long, device=self.device)
                    step_mask = torch.tensor(step_mask_cpu, dtype=torch.long, device=self.device)
                    step_pos = torch.tensor(step_pos_cpu, dtype=torch.long, device=self.device)

                    kv_start = int(attn_mask.shape[1])
                    attn_mask = torch.cat([attn_mask, step_mask], dim=1)
                    out = _forward_cached(
                        self.model,
                        input_ids=step_ids,
                        attention_mask=attn_mask,
                        position_ids=step_pos,
                        cache=cache,
                    )
                    cache = _extract_cache(out)
                    gpu_calls += 1
                    for s in act_slots:
                        verse_passes[slot_to_orig[s]] += 1

                    row_cur = [cursors[s] for s in range(cur_bsz)]
                    row_accepted: list[list[int]] = [[] for _ in range(cur_bsz)]
                    row_done_verifying = [not active[s] for s in range(cur_bsz)]
                    next_tok_0 = [None] * cur_bsz

                    for s in act_slots:
                        orig_i = slot_to_orig[s]
                        t0_tok = drafts[s][0]
                        nxt_c = row_cur[s].step(t0_tok, macro_indices[orig_i])
                        if nxt_c is None:
                            active[s] = False
                            row_done_verifying[s] = True
                        else:
                            row_cur[s] = nxt_c
                            row_accepted[s].append(t0_tok)

                    if norm_mode == "M2":
                        eval_slots: list[int] = []
                        eval_last_k: list[int] = []
                        for s in act_slots:
                            if row_done_verifying[s]:
                                continue
                            orig_i = slot_to_orig[s]
                            m_i = len(drafts[s])
                            for k in range(1, m_i):
                                tok_k = drafts[s][k]
                                nxt_c = row_cur[s].step(tok_k, macro_indices[orig_i])
                                assert nxt_c is not None
                                row_cur[s] = nxt_c
                                row_accepted[s].append(tok_k)
                            generated[orig_i].extend(row_accepted[s])
                            cursors[s] = row_cur[s]
                            row_pos[s] += len(row_accepted[s])
                            accepts[orig_i][draft_kinds[s]] += 1
                            if self.stop_on_ngram_loop:
                                hit_cyc, trim_n = _trim_triple_cycle(generated[orig_i])
                                if hit_cyc:
                                    del generated[orig_i][trim_n:]
                                    active[s] = False
                            if not active[s] or len(generated[orig_i]) >= max_new:
                                active[s] = False
                            else:
                                eval_slots.append(s)
                                eval_last_k.append(m_i - 1)

                        if eval_slots:
                            ev_r_t = torch.tensor(eval_slots, dtype=torch.long, device=self.device)
                            ev_k_t = torch.tensor(eval_last_k, dtype=torch.long, device=self.device)
                            stacked_l = out.logits[ev_r_t, ev_k_t, :]
                            preds_nxt, mask_buf = self._constrained_argmax_subset(
                                stacked_l,
                                [cursors[s] for s in eval_slots],
                                [compiled_all[s] for s in eval_slots],
                                mask_buf=mask_buf,
                            )
                            for s_r, p_tok in zip(eval_slots, preds_nxt):
                                orig_i = slot_to_orig[s_r]
                                if p_tok < 0 or p_tok in macro_indices[orig_i].eos_token_ids:
                                    active[s_r] = False
                                else:
                                    next_tok_0[s_r] = p_tok
                    else:
                        # M3a: vectorized verification k = 0 .. k_step - 1
                        for k in range(k_step):
                            need_slots = [
                                s
                                for s in act_slots
                                if active[s]
                                and not row_done_verifying[s]
                                and k < len(drafts[s])
                            ]
                            if not need_slots:
                                break
                            r_t = torch.tensor(need_slots, dtype=torch.long, device=self.device)
                            preds_k, mask_buf = self._constrained_argmax_subset(
                                out.logits[r_t, k, :],
                                [row_cur[s] for s in need_slots],
                                [compiled_all[s] for s in need_slots],
                                mask_buf=mask_buf,
                            )
                            for s, pred in zip(need_slots, preds_k):
                                orig_i = slot_to_orig[s]
                                m_i = len(drafts[s])
                                if k < m_i - 1:
                                    if pred >= 0 and pred == drafts[s][k + 1]:
                                        nxt_c = row_cur[s].step(pred, macro_indices[orig_i])
                                        if nxt_c is not None:
                                            row_cur[s] = nxt_c
                                            row_accepted[s].append(pred)
                                            continue
                                    row_done_verifying[s] = True
                                    if (
                                        pred < 0
                                        or pred in macro_indices[orig_i].eos_token_ids
                                        or len(generated[orig_i]) + len(row_accepted[s]) >= max_new
                                    ):
                                        next_tok_0[s] = None
                                    else:
                                        next_tok_0[s] = pred
                                else:
                                    row_done_verifying[s] = True
                                    if (
                                        pred < 0
                                        or pred in macro_indices[orig_i].eos_token_ids
                                        or len(generated[orig_i]) + len(row_accepted[s]) >= max_new
                                    ):
                                        next_tok_0[s] = None
                                    else:
                                        next_tok_0[s] = pred

                        # Batch-update KV hole mask once on GPU!
                        acc_step_mask_cpu: list[list[int]] = []
                        act_set = set(act_slots)
                        for s in range(cur_bsz):
                            if s not in act_set:
                                acc_step_mask_cpu.append([0] * k_step)
                                continue
                            orig_i = slot_to_orig[s]
                            acc_len = len(row_accepted[s])
                            acc_step_mask_cpu.append(
                                ([1] * acc_len) + ([0] * (k_step - acc_len))
                            )
                            generated[orig_i].extend(row_accepted[s])
                            cursors[s] = row_cur[s]
                            row_pos[s] += acc_len
                            if acc_len > 1:
                                accepts[orig_i][draft_kinds[s]] += 1
                            else:
                                accepts[orig_i]["token"] += 1
                            if self.stop_on_ngram_loop:
                                hit_cyc, trim_n = _trim_triple_cycle(generated[orig_i])
                                if hit_cyc:
                                    del generated[orig_i][trim_n:]
                                    active[s] = False
                            if next_tok_0[s] is None or len(generated[orig_i]) >= max_new:
                                active[s] = False

                        attn_mask[:, kv_start : kv_start + k_step] = torch.tensor(
                            acc_step_mask_cpu, dtype=torch.long, device=self.device
                        )

            # Trim any mid-word partial subword/UTF-8 bytes if constrained decoding stopped on
            # max_new_tokens or a triple-cycle cut inside a multi-token word.
            if norm_mode in ("M1", "M2", "M3a"):
                for i in range(bsz):
                    generated[i] = _trim_to_last_word_boundary(generated[i], macro_indices[i])

                # Note: in M2/M3a, if the very last active loop emitted final tokens WITHOUT
                # needing another pass (only happened on early all-terminal break), adjust count;
                # otherwise prefill + steps already matches exact GPU calls experienced by row i.

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        wall_time_s = time.perf_counter() - t0
        if self.device.startswith("cuda"):
            cache = None
            attn_mask = None
            next_logits = None
            torch.cuda.empty_cache()

        return self._finalize_verse_results(
            norm_mode=norm_mode,
            generated_list=generated,
            verse_passes=verse_passes,
            accepts_list=accepts,
            macro_indices=macro_indices,
            retrieved_examples_per_verse=retrieved_examples_per_verse,
            wall_time_s=wall_time_s,
            prefill_time_s=prefill_time_s,
            gpu_forward_calls=gpu_calls,
        )

    def _decode_batch_m3b(
        self,
        *,
        prompts: Sequence[str],
        macro_indices: Sequence[MacroUnitIndex],
        max_new: int,
        retrieved_examples_per_verse: Optional[Sequence[Sequence[str]]],
    ) -> BatchedMacroDecodeResult:
        import torch

        dec = MacroSpeculativeDecoder(
            self.model,
            self.tokenizer,
            device=self.device,
            length_alpha=self.length_alpha,
            min_token_logp=self.min_token_logp,
            max_candidates=self.beam_width,
            allow_ngram_beam=False,
            repeat_macro_penalty=self.repeat_macro_penalty,
        )
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results: list[MacroDecodeResult] = []
        for i, (pr, idx) in enumerate(zip(prompts, macro_indices)):
            ret = retrieved_examples_per_verse[i] if retrieved_examples_per_verse is not None else ()
            results.append(
                dec.decode(
                    pr,
                    idx,
                    mode="macro_beam_prob",
                    max_tokens=max_new,
                    retrieved_target_texts=ret,
                )
            )
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        wall_time_s = time.perf_counter() - t0
        if self.device.startswith("cuda"):
            cache = None
            attn_mask = None
            next_logits = None
            torch.cuda.empty_cache()
        total_tokens = sum(r.tokens_generated for r in results)
        total_passes = sum(r.forward_passes for r in results)
        return BatchedMacroDecodeResult(
            mode="M3b",
            results=results,
            wall_time_s=wall_time_s,
            prefill_time_s=0.0,
            total_tokens=total_tokens,
            gpu_forward_calls=total_passes,
            total_verse_passes=total_passes,
            aggregate_tok_per_s=(total_tokens / wall_time_s) if wall_time_s > 0 else 0.0,
            verses_per_s=(len(prompts) / wall_time_s) if wall_time_s > 0 else 0.0,
            mean_tokens_per_pass=(total_tokens / total_passes) if total_passes > 0 else 0.0,
            effective_tokens_per_gpu_call=(total_tokens / total_passes) if total_passes > 0 else 0.0,
        )
