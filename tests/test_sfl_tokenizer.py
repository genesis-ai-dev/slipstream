"""Unit tests for script-blind SFLTokenizer (morphemes, SFL groups, word/clause skip-phemes)."""

from __future__ import annotations

import os
import unittest

import torch

from shunt_diffusion.align import CAND_POOL_SIZE, F_DYN, F_STATIC, SupportModel, build_book_episode, compute_dynamic_features
from shunt_diffusion.data import CORPUS_DIR, SOURCE_FILE, extract_book_verses, load_corpus_lines, load_vref_index, sample_support_pairs
from shunt_diffusion.sfl_tokenizer import SFLTokenizer, discover_vowel_chars
from shunt_diffusion.stage2_infer import load_stage2_model
from shunt_diffusion.stage2_train import get_device


class TestSFLTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vref_idx = load_vref_index()
        cls.src_lines = load_corpus_lines(SOURCE_FILE)

    def test_sukhotin_vowel_discovery_latin_and_arabic(self) -> None:
        hun_lines = load_corpus_lines(os.path.join(CORPUS_DIR, "hun-hun.txt"))
        _, _, hun_sup = sample_support_pairs(self.vref_idx, self.src_lines, hun_lines, 400)
        hun_tok = SFLTokenizer.fit(hun_sup, mode="sfl_skippheme")
        # Must discover core Hungarian vowels without any hardcoded alphabet
        self.assertTrue({"a", "e", "i", "o"}.issubset(hun_tok.vowels))

        arb_lines = load_corpus_lines(os.path.join(CORPUS_DIR, "arb-arbnav.txt"))
        _, _, arb_sup = sample_support_pairs(self.vref_idx, self.src_lines, arb_lines, 400)
        arb_tok = SFLTokenizer.fit(arb_sup, mode="sfl_skippheme")
        # Must classify Arabic diacritics + long vowels (alif/waw/ya)
        self.assertGreaterEqual(len(arb_tok.vowels), 6)
        self.assertTrue("\u064e" in arb_tok.vowels or "\u0627" in arb_tok.vowels)

    def test_lossless_roundtrip_and_oov_drop_across_families(self) -> None:
        for fn in ("ceb-cebulb.txt", "quc-quctt.txt", "hun-hun.txt", "arb-arbnav.txt", "ena-ena.txt"):
            tgt = load_corpus_lines(os.path.join(CORPUS_DIR, fn))
            _, _, t_sup = sample_support_pairs(self.vref_idx, self.src_lines, tgt, 1500)
            _, _, t_1jn = extract_book_verses(self.vref_idx, self.src_lines, tgt, "1JN")
            t0 = SFLTokenizer.fit(t_sup, mode="whole_word")
            t1 = SFLTokenizer.fit(t_sup, mode="morph_group")
            t2 = SFLTokenizer.fit(t_sup, mode="sfl_skippheme")

            v0 = {w for line in t_sup for w in t0.encode(line)}
            v2 = {w for line in t_sup for w in t2.encode(line)}
            oov0 = sum(1 for line in t_1jn for w in t0.encode(line) if w not in v0) / max(
                1, sum(len(t0.encode(line)) for line in t_1jn)
            )
            oov2 = sum(1 for line in t_1jn for w in t2.encode(line) if w not in v2) / max(
                1, sum(len(t2.encode(line)) for line in t_1jn)
            )
            self.assertLess(oov2, oov0, msg=f"Expected OOV reduction on {fn}")

            for tok in (t0, t1, t2):
                for line in t_1jn:
                    gold_norm = " ".join(t0.encode(line))
                    rt = tok.detokenize(tok.encode(line), strip_blanks=False)
                    self.assertEqual(rt, gold_norm, msg=f"Roundtrip mismatch on {fn} ({tok.mode})")

    def test_discovers_circumfixes_skeletons_and_clause_frames(self) -> None:
        ceb_lines = load_corpus_lines(os.path.join(CORPUS_DIR, "ceb-cebulb.txt"))
        _, _, ceb_sup = sample_support_pairs(self.vref_idx, self.src_lines, ceb_lines, 1500)
        ceb_tok = SFLTokenizer.fit(ceb_sup, mode="sfl_skippheme")
        self.assertGreater(len(ceb_tok.whole_vocab), 100)
        self.assertGreater(len(ceb_tok.circumfixes), 5)
        self.assertGreater(len(ceb_tok.groups), 10)
        self.assertGreater(len(ceb_tok.clause_skip_fwd), 5)
        for wl, wr_dict in ceb_tok.clause_skip_fwd.items():
            for wr in wr_dict:
                self.assertNotEqual(wl, wr, msg="Clause skip-frame must not self-loop")
        # Frequent words stay unfragmented single tokens
        freq_w = next(iter(ceb_tok.whole_vocab))
        self.assertEqual(ceb_tok._segment_word(freq_w), [freq_w])

        arb_lines = load_corpus_lines(os.path.join(CORPUS_DIR, "arb-arbnav.txt"))
        _, _, arb_sup = sample_support_pairs(self.vref_idx, self.src_lines, arb_lines, 1500)
        arb_tok = SFLTokenizer.fit(arb_sup, mode="sfl_skippheme")
        self.assertGreater(len(arb_tok.skeleton_vocab), 50)
        self.assertGreater(len(arb_tok.template_vocab), 20)

    def test_framed_blank_detokenization(self) -> None:
        tok = SFLTokenizer(mode="sfl_skippheme")
        annot = tok.detokenize(["ang", "«ka___an»", "[___:glory]", "sa", "dios"], strip_blanks=False)
        self.assertEqual(annot, "ang ka-[___:glory]-an sa dios")
        clean = tok.detokenize(["ang", "«ka___an»", "[___:glory]", "sa", "dios"], strip_blanks=True)
        self.assertEqual(clean, "ang sa dios")

    def test_pluggable_support_model_and_interpolated_slots(self) -> None:
        ceb_lines = load_corpus_lines(os.path.join(CORPUS_DIR, "ceb-cebulb.txt"))
        _, s_sup, t_sup = sample_support_pairs(self.vref_idx, self.src_lines, ceb_lines, 300)
        vr, s_phm, t_phm = extract_book_verses(self.vref_idx, self.src_lines, ceb_lines, "PHM")
        s_tok = SFLTokenizer.fit(s_sup, mode="sfl_skippheme")
        t_tok = SFLTokenizer.fit(t_sup, mode="sfl_skippheme")
        sup = SupportModel(s_sup, t_sup, em_iters=3, src_tokenizer=s_tok, tgt_tokenizer=t_tok)
        ep = build_book_episode(sup, "PHM", vr, s_phm, t_phm, use_gold_lengths=False, max_slots=64)
        self.assertEqual(ep.static_feats.shape[1], 64)

        ckpt_5x = os.path.join(
            os.path.dirname(__file__), "..", "runs", "shunt_diffusion", "checkpoints_10x", "ckpt_5x.pt"
        )
        dev = get_device()
        if os.path.exists(ckpt_5x):
            model = load_stage2_model(ckpt_5x, dev)
        else:
            from shunt_diffusion.stage2_model import ContextualShuntDiffuser

            model = ContextualShuntDiffuser(d_model=192, nhead=6, dim_ff=512, dropout=0.1).to(
                device=dev, dtype=torch.float32
            )
            model.eval()
        v_cnt = len(vr)
        state = torch.full((v_cnt, 64), -1, device=dev, dtype=torch.long)
        sm = torch.ones((v_cnt, 64), device=dev, dtype=torch.bool)
        cf = torch.zeros((v_cnt, 64), device=dev, dtype=torch.float32)
        sl = torch.zeros((v_cnt, 64), device=dev, dtype=torch.float32)
        dyn = compute_dynamic_features(sup, ep, state.cpu().numpy())
        out = model(
            torch.from_numpy(ep.static_feats).to(dev),
            torch.from_numpy(dyn).to(dev),
            state,
            sm,
            cf,
            sl,
            1.0,
            torch.from_numpy(ep.a_src).to(dev),
            True,
        )
        self.assertEqual(out["cand_logits"].shape, (v_cnt, 64, CAND_POOL_SIZE))
        self.assertTrue(torch.isfinite(out["cand_logits"]).all())


if __name__ == "__main__":
    unittest.main()
