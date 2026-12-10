"""Offline unit tests for constrained_translation.fast_macro_decoder."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

from constrained_translation.fast_macro_decoder import FastBatchedMacroDecoder
from constrained_translation.macro_speculator import (
    MacroCandidate,
    MacroUnitIndex,
)


class _SimpleSubwordTokenizer:
    """Deterministic local tokenizer with pad/eos tokens (zero downloads)."""

    def __init__(self, pieces: list[str]) -> None:
        self.eos_token_id = 0
        self.pad_token_id = 1
        self._tok2id: dict[str, int] = {"<eos>": 0, "<pad>": 1, "\n": 2}
        self._id2tok: dict[int, str] = {0: "<eos>", 1: "<pad>", 2: "\n"}
        for p in pieces:
            if p not in self._tok2id:
                tid = len(self._tok2id)
                self._tok2id[p] = tid
                self._id2tok[tid] = p
        self.vocab_size = len(self._tok2id)
        self._pieces = sorted(
            [p for p in self._tok2id if p not in ("<eos>", "<pad>", "\n")],
            key=len,
            reverse=True,
        )

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "\n":
            return [2]
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = None
            for p in self._pieces:
                if text.startswith(p, i):
                    matched = p
                    break
            if matched is not None:
                ids.append(self._tok2id[matched])
                i += len(matched)
            else:
                ch = text[i]
                if ch not in self._tok2id:
                    tid = len(self._tok2id)
                    self._tok2id[ch] = tid
                    self._id2tok[tid] = ch
                    self.vocab_size = len(self._tok2id)
                    self._pieces = sorted(
                        [p for p in self._tok2id if p not in ("<eos>", "<pad>", "\n")],
                        key=len,
                        reverse=True,
                    )
                ids.append(self._tok2id[ch])
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        for tid in ids:
            if skip_special_tokens and tid in (0, 1, 2):
                continue
            out.append(self._id2tok.get(tid, ""))
        return "".join(out)


if _HAS_TORCH:
    class _CausalAttentionMockLM(nn.Module):
        """Tiny causal self-attention LM honoring attention_mask holes and position_ids.

        This genuinely exercises left padding during prefill AND KV-cache hole
        masking (``attention_mask == 0`` on rejected draft slots) + explicit
        ``position_ids`` during batched ``M2`` / ``M3a`` decoding.
        """

        def __init__(self, vocab_size: int, d_model: int = 32, seed: int = 7) -> None:
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(256, d_model)
            with torch.no_grad():
                self.emb.weight.copy_(torch.randn(vocab_size, d_model, generator=g) * 0.6)
                self.pos_emb.weight.copy_(torch.randn(256, d_model, generator=g) * 0.15)
            self.wq = nn.Linear(d_model, d_model, bias=False)
            self.wk = nn.Linear(d_model, d_model, bias=False)
            self.wv = nn.Linear(d_model, d_model, bias=False)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            with torch.no_grad():
                for lin in (self.wq, self.wk, self.wv):
                    lin.weight.copy_(torch.randn(d_model, d_model, generator=g) * 0.4)
                self.lm_head.weight.copy_(torch.randn(vocab_size, d_model, generator=g) * 0.5)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            position_ids: torch.Tensor,
            past_key_values=None,
            use_cache: bool = True,
        ):
            bsz, seq_len = input_ids.shape
            x = self.emb(input_ids) + self.pos_emb(position_ids.clamp(0, 255))
            q = self.wq(x)
            k_new = self.wk(x)
            v_new = self.wv(x)

            if past_key_values is not None:
                k_prev, v_prev = past_key_values
                k_all = torch.cat([k_prev, k_new], dim=1)
                v_all = torch.cat([v_prev, v_new], dim=1)
            else:
                k_all = k_new
                v_all = v_new

            total_kv = k_all.shape[1]
            past_len = total_kv - seq_len

            scores = torch.matmul(q, k_all.transpose(-1, -2)) / math.sqrt(q.shape[-1])

            # Causal mask for query pos (past_len + i) attending to key j
            q_idx = torch.arange(seq_len, device=input_ids.device)[:, None] + past_len
            k_idx = torch.arange(total_kv, device=input_ids.device)[None, :]
            causal = k_idx <= q_idx  # [seq_len, total_kv]

            # Attention mask [bsz, total_kv] zeros out left-pad AND rejected draft KV holes!
            valid = (attention_mask[:, None, :] > 0) & causal[None, :, :]
            scores = scores.masked_fill(~valid, -1e9)
            attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v_all) + x
            logits = self.lm_head(ctx)
            return SimpleNamespace(logits=logits, past_key_values=(k_all, v_all) if use_cache else None)


class TestFastMacroDecoderOffline(unittest.TestCase):
    def _build_fixture(self):
        tok = _SimpleSubwordTokenizer([
            "Prompt:", "A:", "B:", "C:", "D:", " ",
            "ka", "la", "mo", "ni",
            " kal", "a", "mo", "ni",
            " ti", "ta", "ru",
            " pa", "blo",
            " cris", "to",
            " je", "sus",
            ".", ",",
        ])
        support = [
            "kalamoni titaru.",
            "kalamoni pablo.",
            "pablo cristo jesus.",
            "kalamoni cristo jesus.",
            "titaru kalamoni.",
            "kalamoni titaru.",
        ]
        # Force multi-token words so forced chains and speculative mismatches both happen
        tok.encode("Prompt: A: B: C: D:")
        base = MacroUnitIndex.build_language_base(
            support, tok, min_corpus_ngram_freq=2, use_sfl_skipgrams=False
        )
        prompts = [
            "Prompt: kalamoni",
            "Prompt: A: pablo",
            "Prompt: A: B: cristo",
            "Prompt: A: B: C: D: jesus",
        ]
        indices = [
            base.with_retrieved_examples(["kalamoni titaru."], tok),
            base.with_retrieved_examples(["pablo cristo jesus."], tok),
            base.with_retrieved_examples(["cristo kalamoni."], tok),
            base,
        ]
        model = _CausalAttentionMockLM(vocab_size=tok.vocab_size + 4, d_model=32, seed=11)
        model.eval()
        return tok, model, prompts, indices

    def test_batched_m1_matches_single_m1(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        tok, model, prompts, indices = self._build_fixture()
        dec = FastBatchedMacroDecoder(model, tok, device="cpu", max_new_tokens=14)

        batched = dec.decode_batch(prompts, indices, mode="M1", max_tokens=14)
        self.assertEqual(len(batched.results), 4)
        for i in range(4):
            single = dec.decode_batch([prompts[i]], [indices[i]], mode="M1", max_tokens=14)
            self.assertEqual(
                batched.results[i].token_ids,
                single.results[0].token_ids,
                msg=f"Variable-length left-padded M1 diverged on prompt {i}",
            )

    def test_batched_m2_lossless_and_fewer_passes(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        tok, model, prompts, indices = self._build_fixture()
        dec = FastBatchedMacroDecoder(model, tok, device="cpu", max_draft_len=5, max_new_tokens=14)

        r1 = dec.decode_batch(prompts, indices, mode="M1", max_tokens=14)
        r2 = dec.decode_batch(prompts, indices, mode="M2", max_tokens=14)

        for i in range(4):
            self.assertEqual(r2.results[i].token_ids, r1.results[i].token_ids)
        self.assertLessEqual(r2.gpu_forward_calls, r1.gpu_forward_calls)
        self.assertGreaterEqual(r2.mean_tokens_per_pass, r1.mean_tokens_per_pass)

    def test_batched_m3a_lossless_with_ragged_kv_holes(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        tok, model, prompts, indices = self._build_fixture()
        # Use a seed where random logits reject partial speculative drafts, creating KV holes!
        dec = FastBatchedMacroDecoder(model, tok, device="cpu", max_draft_len=5, max_new_tokens=16)

        r1 = dec.decode_batch(prompts, indices, mode="M1", max_tokens=16)
        r3a = dec.decode_batch(prompts, indices, mode="M3a", max_tokens=16)

        for i in range(4):
            self.assertEqual(
                r3a.results[i].token_ids,
                r1.results[i].token_ids,
                msg=f"M3a ragged-KV mismatch vs M1 on item {i}: {r3a.results[i].token_ids} vs {r1.results[i].token_ids}",
            )
            self.assertGreaterEqual(r3a.results[i].tokens_per_pass, r1.results[i].tokens_per_pass)
            self.assertLessEqual(r3a.results[i].forward_passes, r1.results[i].forward_passes)

    def test_m3a_respects_priority_macros(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        tok, model, prompts, indices = self._build_fixture()
        # Attach a priority macro matching what the model actually emits first
        dec = FastBatchedMacroDecoder(model, tok, device="cpu", max_draft_len=5, max_new_tokens=10)
        r1 = dec.decode_batch([prompts[0]], [indices[0]], mode="M1", max_tokens=10)
        gen = r1.results[0].token_ids
        if len(gen) >= 2:
            # Make a priority macro out of a suffix subsequence of gen so it gets proposed!
            idx_custom = MacroUnitIndex(
                trie_any=indices[0].trie_any,
                trie_after_word=indices[0].trie_after_word,
                attested_vocab=indices[0].attested_vocab,
                require_spaces=indices[0].require_spaces,
                eos_token_ids=indices[0].eos_token_ids,
                example_ngrams=indices[0].example_ngrams,
                corpus_ngrams=indices[0].corpus_ngrams,
                example_start_ngrams=indices[0].example_start_ngrams,
                corpus_start_ngrams=indices[0].corpus_start_ngrams,
                skip_triggers=indices[0].skip_triggers,
                priority_macros=(
                    MacroCandidate(
                        token_ids=tuple(gen[:2]),
                        surface="lock",
                        kind="shunt_term_lock",
                        priority=250.0,
                    ),
                ),
            )
            # Only test proposal if valid as single sequence; always lossless vs M1
            r_p = dec.decode_batch([prompts[0]], [idx_custom], mode="M3a", max_tokens=10)
            self.assertEqual(r_p.results[0].token_ids, gen)

    def test_triple_cycle_guard_trims_runaway_loop(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        from constrained_translation.fast_macro_decoder import _trim_triple_cycle

        seq = [10, 11, 20, 21, 20, 21, 20, 21]
        hit, cut = _trim_triple_cycle(seq)
        self.assertTrue(hit)
        self.assertEqual(seq[:cut], [10, 11, 20, 21])

        tok = _SimpleSubwordTokenizer(["Prompt:", " ", "ma", "na", " "])
        support = ["mana", "mana", "mana"]
        idx = MacroUnitIndex.build_language_base(
            support, tok, min_corpus_ngram_freq=2, use_sfl_skipgrams=False
        )

        # Deterministic looping LM that ALWAYS emits "mana " tokens with logit +10
        ma_t, na_t = tok.encode("mana")
        sp_t = tok.encode(" ")[0]

        class _LoopingLM:
            def forward(self, input_ids, attention_mask, position_ids, past_key_values=None, use_cache=True):
                bsz, seq_len = input_ids.shape
                past_len = past_key_values if past_key_values is not None else 0
                logits = torch.full((bsz, seq_len, tok.vocab_size + 2), -20.0, dtype=torch.float32)
                for b in range(bsz):
                    for s in range(seq_len):
                        last = int(input_ids[b, s].item())
                        if last == ma_t:
                            logits[b, s, na_t] = 10.0
                        elif last == na_t:
                            logits[b, s, sp_t] = 10.0
                        else:
                            logits[b, s, ma_t] = 10.0
                return SimpleNamespace(logits=logits, past_key_values=past_len + seq_len)

            def __call__(self, **kw):
                return self.forward(**kw)

        dec = FastBatchedMacroDecoder(
            _LoopingLM(), tok, device="cpu", max_new_tokens=30, stop_on_ngram_loop=True
        )
        res = dec.decode_batch(["Prompt:"], [idx], mode="M1", max_tokens=30)
        # Should stop well below max_new_tokens=30 instead of repeating 10x!
        self.assertLess(res.results[0].tokens_generated, 15)

    def test_micro_batch_chunking_matches_full_batch(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        tok, model, prompts, indices = self._build_fixture()
        dec = FastBatchedMacroDecoder(model, tok, device="cpu", max_draft_len=4, max_new_tokens=14)
        full = dec.decode_batch(prompts, indices, mode="M3a", max_tokens=14, batch_size=None)
        chunked = dec.decode_batch(prompts, indices, mode="M3a", max_tokens=14, batch_size=2)
        self.assertEqual(len(chunked.results), len(full.results))
        for rf, rc in zip(full.results, chunked.results):
            self.assertEqual(rc.token_ids, rf.token_ids)
        self.assertEqual(chunked.total_tokens, full.total_tokens)

    def test_active_row_compaction_matches_uncompacted(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        tok = _SimpleSubwordTokenizer([
            "Fast:", "Long:", "A:", " ",
            "ka", "la", "mo", "ni",
            " pa", "blo", " ti", "ta", "ru", ".",
        ])
        support = [
            "kalamoni titaru.",
            "kalamoni pablo.",
            "pablo kalamoni.",
            "kalamoni titaru.",
        ]
        base = MacroUnitIndex.build_language_base(
            support, tok, min_corpus_ngram_freq=2, use_sfl_skipgrams=False
        )
        # 6 prompts: 4 have tiny 2-3 char sequences (or force EOS via custom model), 2 run longer
        # Create custom LM that emits EOS at step 2 for prompts containing "Fast:" and runs 10 steps for "Long:"
        ka_t = tok.encode("kalamoni")
        sp_pa = tok.encode(" pablo")
        fast_tok = tok.encode("Fast:")[0]

        class _MixedLengthLM(nn.Module):
            def __init__(self, vocab_size: int) -> None:
                super().__init__()
                self.vocab_size = vocab_size
                self._dummy = nn.Parameter(torch.zeros(1))

            def forward(self, input_ids, attention_mask, position_ids, past_key_values=None, use_cache=True):
                bsz, seq_len = input_ids.shape
                # Store [bsz, seq_len] token history cleanly inside tuple KV cache so compaction is exercised!
                k = torch.cat([past_key_values[0], input_ids], dim=1) if past_key_values is not None else input_ids
                v = k.clone()
                logits = torch.full((bsz, seq_len, self.vocab_size), -20.0, dtype=torch.float32)
                for b in range(bsz):
                    is_fast = bool((k[b] == fast_tok).any().item())
                    for s in range(seq_len):
                        pos = int(position_ids[b, s].item())
                        last = int(input_ids[b, s].item())
                        if is_fast and pos >= 3:
                            logits[b, s, tok.eos_token_id] = 10.0
                        elif last == ka_t[-1]:
                            logits[b, s, sp_pa[0]] = 10.0
                        elif last in sp_pa:
                            nxt = sp_pa[sp_pa.index(last) + 1] if sp_pa.index(last) + 1 < len(sp_pa) else ka_t[0]
                            logits[b, s, nxt] = 10.0
                        elif last in ka_t:
                            nxt = ka_t[ka_t.index(last) + 1]
                            logits[b, s, nxt] = 10.0
                        else:
                            logits[b, s, ka_t[0]] = 10.0
                return SimpleNamespace(logits=logits, past_key_values=(k, v) if use_cache else None)

        lm = _MixedLengthLM(tok.vocab_size + 4)
        prompts = [
            "Fast: A:",
            "Long: A: kalamoni",
            "Fast: pablo",
            "Fast: kalamoni",
            "Long: pablo titaru",
            "Fast: titaru",
        ]
        indices = [base] * 6
        dec_compact = FastBatchedMacroDecoder(
            lm, tok, device="cpu", max_draft_len=4, max_new_tokens=14, compact_active_rows=True, stop_on_ngram_loop=False
        )
        dec_plain = FastBatchedMacroDecoder(
            lm, tok, device="cpu", max_draft_len=4, max_new_tokens=14, compact_active_rows=False, stop_on_ngram_loop=False
        )
        for mode in ("M0", "M1", "M2", "M3a"):
            rc = dec_compact.decode_batch(prompts, indices, mode=mode, max_tokens=14)
            rp = dec_plain.decode_batch(prompts, indices, mode=mode, max_tokens=14)
            self.assertEqual(
                [x.token_ids for x in rc.results],
                [x.token_ids for x in rp.results],
                msg=f"Active-row compaction diverged on mode={mode}",
            )


if __name__ == "__main__":
    unittest.main()
