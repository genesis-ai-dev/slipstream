"""Offline unit tests for constrained_translation.macro_speculator."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from constrained_translation.macro_speculator import (
    MacroSpeculativeDecoder,
    MacroUnitIndex,
    TokenTrie,
    char_4gram_jaccard,
)


class _MockSubwordTokenizer:
    """Deterministic subword tokenizer (no HuggingFace download required).

    Splits words on whitespace and maps known subword chunks so multi-token
    words, leading-space BPE forms, punctuation, and EOS behave realistically.
    """

    def __init__(self, vocab: list[str]) -> None:
        self.eos_token_id = 0
        self._tok2id: dict[str, int] = {"<eos>": 0, "\n": 1}
        self._id2tok: dict[int, str] = {0: "<eos>", 1: "\n"}
        for idx, tok in enumerate(vocab, start=2):
            self._tok2id[tok] = idx
            self._id2tok[idx] = tok
        self.vocab_size = len(self._tok2id)
        # Sort longest pieces first for greedy tokenization
        self._pieces = sorted(
            [t for t in self._tok2id if t not in ("<eos>", "\n")],
            key=len,
            reverse=True,
        )

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "\n":
            return [1]
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = None
            for piece in self._pieces:
                if text.startswith(piece, i):
                    matched = piece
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
                        [t for t in self._tok2id if t not in ("<eos>", "\n")],
                        key=len,
                        reverse=True,
                    )
                ids.append(self._tok2id[ch])
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out: list[str] = []
        for tid in ids:
            if skip_special_tokens and tid in (0, 1):
                continue
            out.append(self._id2tok.get(tid, ""))
        return "".join(out)


class _RuleBasedMockLM:
    """Tiny deterministic causal LM returning exact rule-based next-token logits.

    Tracks sequence prefix + dummy KV cache so forward passes on batched and
    single sequences behave identically to a HuggingFace causal LM.
    """

    def __init__(self, tok: _MockSubwordTokenizer, rules: dict[tuple[int, ...], dict[int, float]]) -> None:
        self.tok = tok
        self.rules = rules

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        import torch

        bsz, seq_len = input_ids.shape
        prefix = past_key_values if past_key_values is not None else [[] for _ in range(bsz)]
        new_cache = []
        logits = torch.full((bsz, seq_len, self.tok.vocab_size), -20.0, dtype=torch.float32)

        for b in range(bsz):
            hist = list(prefix[b])
            for s in range(seq_len):
                tid = int(input_ids[b, s].item())
                hist.append(tid)
                key = tuple(hist[-6:])
                dist = None
                for klen in range(len(key), -1, -1):
                    sub = key[-klen:] if klen > 0 else ()
                    if sub in self.rules:
                        dist = self.rules[sub]
                        break
                if dist is None:
                    logits[b, s, self.tok.eos_token_id] = 0.0
                else:
                    for nxt_tid, val in dist.items():
                        logits[b, s, nxt_tid] = val
            new_cache.append(hist)

        return SimpleNamespace(logits=logits, past_key_values=new_cache)

    def forward(self, input_ids=None, past_key_values=None, use_cache=True):
        return self(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)


# Patch _clone_cache / _select_cache_batch_idx compatibility for list-based mock cache
def _patch_mock_cache():
    import constrained_translation.macro_speculator as ms

    orig_clone = ms._clone_cache
    orig_select = ms._select_cache_batch_idx

    def _clone(cache, batch_repeat=1):
        if isinstance(cache, list):
            if batch_repeat <= 1:
                return [list(row) for row in cache]
            return [list(row) for row in cache for _ in range(batch_repeat)]
        return orig_clone(cache, batch_repeat=batch_repeat)

    def _select(cache, idx):
        if isinstance(cache, list):
            return [list(cache[idx])]
        return orig_select(cache, idx)

    return orig_clone, orig_select, _clone, _select


class TestMacroSpeculatorOffline(unittest.TestCase):
    def test_char_4gram_jaccard_sanity(self) -> None:
        self.assertAlmostEqual(char_4gram_jaccard("hello world", "hello world"), 1.0)
        self.assertLess(char_4gram_jaccard("hello world", "completely different"), 0.1)

    def test_token_trie_forced_chain_precomputation(self) -> None:
        trie = TokenTrie()
        trie.insert((10, 11, 12, 13), freq=5, surface="abcd")
        trie.finalize()
        self.assertEqual(trie.nodes[1].forced_chain, (11, 12, 13))

    def test_m2_and_m3a_match_m1_with_fewer_forward_passes(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")

        import constrained_translation.macro_speculator as ms

        tok = _MockSubwordTokenizer([
            "Prompt:", " ", "kal", "a", "mo", "ni",
            " kal", " ti", "ka", "la", ".",
        ])
        support = [
            "kalamoni tikala.",
            "kalamoni tikala.",
            "kalamoni tikala.",
        ]
        index = MacroUnitIndex.build_language_base(
            support, tok, min_corpus_ngram_freq=2, use_sfl_skipgrams=False
        ).with_retrieved_examples(["kalamoni tikala."], tok)

        p_ids = tuple(tok.encode("Prompt:"))
        kal = tok.encode("kalamoni")  # ["kal", "a", "mo", "ni"]
        sp_tik = tok.encode(" tikala")  # [" ti", "ka", "la"]
        dot = tok.encode(".")

        # Deterministic LM prefers: kalamoni tikala.
        rules: dict[tuple[int, ...], dict[int, float]] = {
            p_ids[-6:]: {kal[0]: 5.0},
            (kal[0],): {kal[1]: 5.0},
            (kal[0], kal[1]): {kal[2]: 5.0},
            (kal[0], kal[1], kal[2]): {kal[3]: 5.0},
            tuple(kal): {sp_tik[0]: 5.0},
            (sp_tik[0],): {sp_tik[1]: 5.0},
            (sp_tik[0], sp_tik[1]): {sp_tik[2]: 5.0},
            tuple(sp_tik): {dot[0]: 5.0},
            (dot[0],): {tok.eos_token_id: 5.0},
        }
        lm = _RuleBasedMockLM(tok, rules)
        dec = MacroSpeculativeDecoder(lm, tok, device="cpu")

        orig_clone, orig_select, mc, msel = _patch_mock_cache()
        ms._clone_cache = mc
        ms._select_cache_batch_idx = msel
        try:
            r1 = dec.decode("Prompt:", index, mode="trie_token", max_tokens=20)
            r2 = dec.decode("Prompt:", index, mode="trie_fast_forward", max_tokens=20)
            r3a = dec.decode(
                "Prompt:",
                index,
                mode="macro_spec_lossless",
                max_tokens=20,
                retrieved_target_texts=["kalamoni tikala."],
            )
        finally:
            ms._clone_cache = orig_clone
            ms._select_cache_batch_idx = orig_select

        self.assertEqual(r1.text, "kalamoni tikala.")
        self.assertEqual(r2.text, r1.text)
        self.assertEqual(r3a.text, r1.text)
        self.assertLess(r2.forward_passes, r1.forward_passes)
        self.assertLess(r3a.forward_passes, r1.forward_passes)
        self.assertGreater(r3a.tokens_per_pass, r1.tokens_per_pass)

    def test_m3b_escapes_garden_path_bpe_trap_and_respects_floor(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")

        import constrained_translation.macro_speculator as ms

        tok = _MockSubwordTokenizer([
            "TrapPrompt:", "ba", "d", "t", "go", "od", "word", " ",
        ])
        support = ["bad", "goodword", "bad", "goodword"]
        index = MacroUnitIndex.build_language_base(
            support, tok, min_corpus_ngram_freq=2, use_sfl_skipgrams=False
        )

        p_ids = tuple(tok.encode("TrapPrompt:"))
        t_ba, t_d = tok.encode("bad")
        t_unattested_t = tok.encode("t")[0]
        t_go, t_od, t_word = tok.encode("goodword")

        # Trap: "ba" beats "go" on step 1 (-0.2 vs -0.7) because the LM actually wants
        # to say unattested "bat" (t_unattested_t: 0.0), making attested "d" very unlikely (-12.0).
        # Meanwhile "goodword" has high joint probability (-0.7 - 0.1 - 0.1 = -0.9).
        rules: dict[tuple[int, ...], dict[int, float]] = {
            p_ids[-6:]: {t_ba: -0.2, t_go: -0.7},
            (t_ba,): {t_unattested_t: 0.0, t_d: -12.0},
            (t_d,): {tok.eos_token_id: 0.0},
            (t_go,): {t_od: -0.1},
            (t_go, t_od): {t_word: -0.1},
            (t_go, t_od, t_word): {tok.eos_token_id: 0.0},
        }
        lm = _RuleBasedMockLM(tok, rules)
        dec = MacroSpeculativeDecoder(lm, tok, device="cpu", min_token_logp=-8.0)

        orig_clone, orig_select, mc, msel = _patch_mock_cache()
        ms._clone_cache = mc
        ms._select_cache_batch_idx = msel
        try:
            r1 = dec.decode("TrapPrompt:", index, mode="trie_token", max_tokens=10)
            r3b = dec.decode("TrapPrompt:", index, mode="macro_beam_prob", max_tokens=10)
        finally:
            ms._clone_cache = orig_clone
            ms._select_cache_batch_idx = orig_select

        self.assertEqual(r1.text, "bad")
        self.assertEqual(r3b.text, "goodword")

    def test_m3b_repetition_penalty_breaks_consecutive_loop(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")

        import constrained_translation.macro_speculator as ms

        tok = _MockSubwordTokenizer([
            "LoopPrompt:", "ma", "na", " pa", "ta", " ",
        ])
        support = ["mana", "pata", "mana pata", "mana pata"]
        index = MacroUnitIndex.build_language_base(
            support, tok, min_corpus_ngram_freq=2, use_sfl_skipgrams=False
        )

        p_ids = tuple(tok.encode("LoopPrompt:"))
        w1 = tok.encode("mana")       # ["ma", "na"]
        sp_w1 = tok.encode(" mana")   # [" ", "ma", "na"]
        sp_w2 = tok.encode(" pata")   # [" pa", "ta"]

        # LM strongly favors repeating "mana" forever unless penalized.
        rules: dict[tuple[int, ...], dict[int, float]] = {
            p_ids[-6:]: {w1[0]: -0.2, sp_w2[0]: -0.9},
            (w1[0],): {w1[1]: -0.1},
            (w1[0], w1[1]): {sp_w1[0]: -0.2, sp_w2[0]: -0.7},
            (sp_w1[0],): {sp_w1[1]: -0.1},
            (sp_w1[0], sp_w1[1]): {sp_w1[2]: -0.1},
            tuple(sp_w1): {sp_w1[0]: -0.2, sp_w2[0]: -0.7},
            (sp_w2[0],): {sp_w2[1]: -0.1},
            tuple(sp_w2): {tok.eos_token_id: -0.1},
        }
        lm = _RuleBasedMockLM(tok, rules)
        dec_no_pen = MacroSpeculativeDecoder(
            lm, tok, device="cpu", min_token_logp=-5.0, repeat_macro_penalty=0.0
        )
        dec_pen = MacroSpeculativeDecoder(
            lm, tok, device="cpu", min_token_logp=-5.0, repeat_macro_penalty=2.0
        )

        orig_clone, orig_select, mc, msel = _patch_mock_cache()
        ms._clone_cache = mc
        ms._select_cache_batch_idx = msel
        try:
            r_loop = dec_no_pen.decode("LoopPrompt:", index, mode="macro_beam_prob", max_tokens=10)
            r_fixed = dec_pen.decode("LoopPrompt:", index, mode="macro_beam_prob", max_tokens=10)
        finally:
            ms._clone_cache = orig_clone
            ms._select_cache_batch_idx = orig_select

        self.assertGreaterEqual(r_loop.text.count("mana"), 2)
        self.assertIn("pata", r_fixed.text)
        self.assertEqual(r_fixed.text, "mana pata")


if __name__ == "__main__":
    unittest.main()
