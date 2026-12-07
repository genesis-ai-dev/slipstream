"""Unit tests for zero-leakage eBible loading, IBM1/dynamic features, FastNat/FastIso bridge, and Stage 2 MPS diffuser."""

from __future__ import annotations

import os
import unittest

import numpy as np
import torch

from shunt_diffusion.align import (
    BLANK_IDX,
    CAND_POOL_SIZE,
    F_DYN,
    F_STATIC,
    MAX_SLOTS,
    SupportModel,
    build_book_episode,
    compute_dynamic_features,
)
from shunt_diffusion.data import (
    CORPUS_DIR,
    HELD_OUT_BOOKS,
    HELD_OUT_FAMILIES,
    OPEN_LICENCE_TYPES,
    SOURCE_FILE,
    build_train_test_split,
    extract_book_verses,
    load_corpus_lines,
    load_vref_index,
    sample_support_pairs,
    tokenize,
)
from shunt_diffusion.fast_bridge import FastBridgeSession
from shunt_diffusion.metrics import compute_epistemic_blank_metrics
from shunt_diffusion.stage1_nonneural import decode_shunt_nonneural, decode_verse_only
from shunt_diffusion.stage2_infer import load_stage2_model
from shunt_diffusion.stage2_model import (
    ContextualShuntDiffuser,
    HierarchicalShuntDiffuser,
    count_parameters,
)
from shunt_diffusion.stage2_train import (
    EPISODE_BOOKS,
    SUPPORT_EXCL_BOOKS,
    compute_slot_src_ids,
    compute_slot_sup_log,
    get_device,
)


class TestShuntDiffusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vref_idx = load_vref_index()
        cls.src_lines = load_corpus_lines(SOURCE_FILE)
        cls.train_corpora, cls.test_corpora = build_train_test_split(cls.vref_idx)

    def test_open_licences_only_and_disjoint_families(self) -> None:
        self.assertEqual(len(self.test_corpora), 6)
        self.assertGreaterEqual(len(self.train_corpora), 30)
        for c in self.train_corpora + self.test_corpora:
            self.assertIn(c.licence_type, OPEN_LICENCE_TYPES)
            self.assertNotEqual(c.iso, "eng")

        train_fams = {c.family_name for c in self.train_corpora}
        test_fams = {c.family_name for c in self.test_corpora}
        self.assertTrue(train_fams.isdisjoint(test_fams))
        self.assertTrue(train_fams.isdisjoint(HELD_OUT_FAMILIES))
        self.assertTrue(test_fams.issubset(HELD_OUT_FAMILIES))

    def test_book_disjointness_in_support_and_training(self) -> None:
        self.assertTrue(HELD_OUT_BOOKS.isdisjoint(set(EPISODE_BOOKS)))
        self.assertTrue(HELD_OUT_BOOKS.issubset(SUPPORT_EXCL_BOOKS))

        ceb_path = os.path.join(CORPUS_DIR, "ceb-cebulb.txt")
        ceb_lines = load_corpus_lines(ceb_path)
        vrefs, s_sup, t_sup = sample_support_pairs(self.vref_idx, self.src_lines, ceb_lines, 300)
        self.assertEqual(len(vrefs), 300)
        for vr in vrefs:
            book = vr.split(" ", 1)[0]
            self.assertNotIn(book, HELD_OUT_BOOKS)

    def test_unicode_script_blind_tokenizer(self) -> None:
        lat = tokenize("In the beginning, God's Word!")
        self.assertEqual(lat, ["in", "the", "beginning", "god's", "word"])
        arb = tokenize("نَكْتُبُ إِلَيْكُمْ عَمَّا كَانَ مِنَ الْبَدَايَةِ")
        self.assertEqual(len(arb), 6)
        jpn = tokenize("初めからあったもの")
        self.assertGreater(len(jpn), 3)

    def test_support_model_and_dynamic_features(self) -> None:
        ceb_lines = load_corpus_lines(os.path.join(CORPUS_DIR, "ceb-cebulb.txt"))
        _, s_sup, t_sup = sample_support_pairs(self.vref_idx, self.src_lines, ceb_lines, 300)
        sup = SupportModel(s_sup, t_sup, em_iters=3)
        vr, s_phm, t_phm = extract_book_verses(self.vref_idx, self.src_lines, ceb_lines, "PHM")
        ep = build_book_episode(sup, "PHM", vr, s_phm, t_phm, use_gold_lengths=True)

        v_count = len(vr)
        self.assertEqual(ep.static_feats.shape, (v_count, MAX_SLOTS, CAND_POOL_SIZE, F_STATIC))
        self.assertEqual(ep.a_src.shape, (v_count, v_count))
        self.assertTrue(np.isfinite(ep.static_feats).all())
        self.assertTrue(np.isfinite(ep.a_src).all())

        state = np.full((v_count, MAX_SLOTS), -1, dtype=np.int64)
        state[:, 0] = 0
        dyn = compute_dynamic_features(sup, ep, state)
        self.assertEqual(F_DYN, 8)
        self.assertEqual(dyn.shape, (v_count, MAX_SLOTS, CAND_POOL_SIZE, F_DYN))
        self.assertTrue(np.isfinite(dyn).all())

        # Verify channel 6 (verse_cand_usage) triggers on slot j=1 when slot j=0 commits cand 0
        self.assertGreater(float(dyn[0, 1, 0, 6]), 0.0)
        self.assertEqual(float(dyn[0, 0, 0, 6]), 0.0)

        # Verify channel 7 (verse_src_already_covered) triggers for a non-closed candidate sharing source idx
        non_closed = [
            c for c in range(CAND_POOL_SIZE)
            if not ep.cand_is_closed[0, c] and ep.cand_best_src_idx[0, c] >= 0
        ]
        if non_closed:
            c_nc = non_closed[0]
            state[0, 0] = c_nc
            dyn2 = compute_dynamic_features(sup, ep, state)
            self.assertEqual(float(dyn2[0, 1, c_nc, 7]), 1.0)
            self.assertEqual(float(dyn2[0, 0, c_nc, 7]), 0.0)

        # Verify LeanSupport matches SupportModel dynamic features
        lean = sup.to_lean()
        dyn_lean = compute_dynamic_features(lean, ep, state)
        np.testing.assert_allclose(dyn2 if non_closed else dyn, dyn_lean, atol=1e-6)

    def test_fast_bridge_roundtrip(self) -> None:
        ceb_lines = load_corpus_lines(os.path.join(CORPUS_DIR, "ceb-cebulb.txt"))
        _, s_sup, t_sup = sample_support_pairs(self.vref_idx, self.src_lines, ceb_lines, 150)
        _, s_phm, t_phm = extract_book_verses(self.vref_idx, self.src_lines, ceb_lines, "PHM")
        with FastBridgeSession(s_sup, t_sup) as fb:
            shunt = fb.shunt_feedback(s_phm, t_phm)
            self.assertTrue(shunt["ok"])
            self.assertIn("termSplits", shunt)
            self.assertEqual(len(shunt["spanFlags"]), len(s_phm))

            ev = fb.eval_drafts(
                [{"name": "gold", "sources": s_phm, "clean_drafts": t_phm, "references": t_phm}]
            )
            self.assertEqual(len(ev), 1)
            self.assertAlmostEqual(ev[0]["chrfAll"], 100.0, places=2)

    def test_stage2_model_mps_forward_backward_and_no_lang_id(self) -> None:
        device = get_device()
        model = HierarchicalShuntDiffuser(d_model=192, nhead=6, dim_ff=512, dropout=0.1).to(
            device=device, dtype=torch.float32
        )
        n_params = count_parameters(model)
        self.assertLess(n_params, 5_000_000)
        self.assertGreater(n_params, 500_000)
        for name, _ in model.named_parameters():
            self.assertNotIn("lang", name.lower())

        v_count, l_len, c_size = 12, MAX_SLOTS, CAND_POOL_SIZE
        static_t = torch.rand((v_count, l_len, c_size, F_STATIC), device=device, dtype=torch.float32)
        static_t[..., 11] = 1.0
        dyn_t = torch.randn((v_count, l_len, c_size, F_DYN), device=device, dtype=torch.float32)
        state_t = torch.full((v_count, l_len), -1, device=device, dtype=torch.long)
        state_t[:, :4] = 1
        slot_mask = torch.zeros((v_count, l_len), device=device, dtype=torch.bool)
        slot_mask[:, :18] = True
        conf_t = torch.rand((v_count, l_len), device=device, dtype=torch.float32)
        sup_log_t = torch.rand((v_count, l_len), device=device, dtype=torch.float32)
        a_src = torch.eye(v_count, device=device, dtype=torch.float32)

        out = model(
            static_t,
            dyn_t,
            state_t,
            slot_mask,
            conf_t,
            sup_log_t,
            step_t=0.5,
            a_src=a_src,
            use_macro=True,
        )
        self.assertEqual(out["cand_logits"].shape, (v_count, l_len, CAND_POOL_SIZE))
        self.assertEqual(out["blank_logits"].shape, (v_count, l_len))
        self.assertEqual(out["remask_logits"].shape, (v_count, l_len))
        self.assertTrue(torch.isfinite(out["cand_logits"]).all())
        self.assertTrue(torch.isfinite(out["blank_logits"]).all())

        loss = out["cand_logits"].mean() + out["blank_logits"].mean() + out["remask_logits"].mean()
        loss.backward()
        has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        self.assertTrue(has_grad)

    def test_scarce_support_increases_blank_rate(self) -> None:
        ceb_lines = load_corpus_lines(os.path.join(CORPUS_DIR, "ceb-cebulb.txt"))
        vr, s_1jn, t_1jn = extract_book_verses(self.vref_idx, self.src_lines, ceb_lines, "1JN")

        _, s_rich, t_rich = sample_support_pairs(self.vref_idx, self.src_lines, ceb_lines, 1500)
        sup_rich = SupportModel(s_rich, t_rich, em_iters=4)
        ep_rich = build_book_episode(sup_rich, "1JN", vr, s_1jn, t_1jn, use_gold_lengths=False)
        res_rich = decode_shunt_nonneural(sup_rich, ep_rich, fast_bridge=None)
        m_rich = compute_epistemic_blank_metrics(ep_rich, sup_rich, res_rich.state)

        _, s_scarce, t_scarce = sample_support_pairs(self.vref_idx, self.src_lines, ceb_lines, 250)
        sup_scarce = SupportModel(s_scarce, t_scarce, em_iters=4)
        ep_scarce = build_book_episode(sup_scarce, "1JN", vr, s_1jn, t_1jn, use_gold_lengths=False)
        res_scarce = decode_shunt_nonneural(sup_scarce, ep_scarce, fast_bridge=None)
        m_scarce = compute_epistemic_blank_metrics(ep_scarce, sup_scarce, res_scarce.state)

        self.assertGreater(m_scarce["blank_rate"], m_rich["blank_rate"])

    def test_contextual_shunt_diffuser_forward_gradients_and_edge_cases(self) -> None:
        import tempfile

        device = get_device()
        cfg = {"d_model": 192, "nhead": 6, "dim_ff": 512, "dropout": 0.1}
        model = ContextualShuntDiffuser(**cfg).to(device=device, dtype=torch.float32)
        n_params = count_parameters(model)
        self.assertGreaterEqual(n_params, 1_400_000)
        self.assertLessEqual(n_params, 2_600_000)
        for name, _ in model.named_parameters():
            self.assertNotIn("lang", name.lower())

        ceb_lines = load_corpus_lines(os.path.join(CORPUS_DIR, "ceb-cebulb.txt"))
        _, s_sup, t_sup = sample_support_pairs(self.vref_idx, self.src_lines, ceb_lines, 300)
        sup = SupportModel(s_sup, t_sup, em_iters=3)
        vr, s_phm, t_phm = extract_book_verses(self.vref_idx, self.src_lines, ceb_lines, "PHM")
        ep = build_book_episode(sup, "PHM", vr, s_phm, t_phm, use_gold_lengths=True)

        v_count, l_len = ep.static_feats.shape[:2]
        state_np = np.full((v_count, l_len), -1, dtype=np.int64)
        state_np[:, :3] = 0
        dyn_np = compute_dynamic_features(sup, ep, state_np)
        sup_log_np = compute_slot_sup_log(sup, ep)
        src_ids_np = compute_slot_src_ids(ep)
        slot_mask_np = np.zeros((v_count, l_len), dtype=bool)
        for v in range(v_count):
            slot_mask_np[v, : int(ep.slot_lengths[v])] = True

        static_t = torch.from_numpy(ep.static_feats).to(device=device, dtype=torch.float32)
        dyn_t = torch.from_numpy(dyn_np).to(device=device, dtype=torch.float32)
        state_t = torch.from_numpy(state_np).to(device=device, dtype=torch.long)
        slot_mask = torch.from_numpy(slot_mask_np).to(device=device, dtype=torch.bool)
        conf_t = torch.rand((v_count, l_len), device=device, dtype=torch.float32)
        sup_log_t = torch.from_numpy(sup_log_np).to(device=device, dtype=torch.float32)
        src_ids_t = torch.from_numpy(src_ids_np).to(device=device, dtype=torch.long)
        a_src_t = torch.from_numpy(ep.a_src).to(device=device, dtype=torch.float32)

        model.zero_grad(set_to_none=True)
        out = model(
            static_t,
            dyn_t,
            state_t,
            slot_mask,
            conf_t,
            sup_log_t,
            step_t=0.6,
            a_src=a_src_t,
            use_macro=True,
            slot_src_ids=src_ids_t,
        )
        self.assertEqual(out["cand_logits"].shape, (v_count, l_len, CAND_POOL_SIZE))
        self.assertEqual(out["blank_logits"].shape, (v_count, l_len))
        self.assertEqual(out["remask_logits"].shape, (v_count, l_len))
        self.assertTrue(torch.isfinite(out["cand_logits"]).all())
        self.assertTrue(torch.isfinite(out["blank_logits"]).all())
        self.assertTrue(torch.isfinite(out["remask_logits"]).all())

        loss = out["cand_logits"].mean() + out["blank_logits"].mean() + out["remask_logits"].mean()
        loss.backward()
        for p in (
            model.layers[0].cross_attn.q_proj.weight,
            model.reg_queries,
            model.time_bias_mlps[0][0].weight,
        ):
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().sum().item()), 0.0)

        with torch.no_grad():
            # use_macro=False
            out_nomacro = model(
                static_t, dyn_t, state_t, slot_mask, conf_t, sup_log_t,
                step_t=0.6, a_src=a_src_t, use_macro=False, slot_src_ids=src_ids_t,
            )
            self.assertTrue(torch.isfinite(out_nomacro["cand_logits"]).all())

            # V == 1 and slot_src_ids=None
            out_v1 = model(
                static_t[:1], dyn_t[:1], state_t[:1], slot_mask[:1], conf_t[:1], sup_log_t[:1],
                step_t=0.3, a_src=a_src_t[:1, :1], use_macro=True, slot_src_ids=None,
            )
            self.assertTrue(torch.isfinite(out_v1["cand_logits"]).all())

            # V == 2 (k_eff == 1)
            out_v2 = model(
                static_t[:2], dyn_t[:2], state_t[:2], slot_mask[:2], conf_t[:2], sup_log_t[:2],
                step_t=0.8, a_src=a_src_t[:2, :2], use_macro=True, slot_src_ids=src_ids_t[:2],
            )
            self.assertTrue(torch.isfinite(out_v2["cand_logits"]).all())

            # Ablation flags must all produce finite outputs without NaN (including V == 1 with ablate_register)
            for ab_kwargs in (
                {"ablate_neighbors": True},
                {"ablate_register": True},
                {"ablate_rel_bias": True},
            ):
                out_ab = model(
                    static_t, dyn_t, state_t, slot_mask, conf_t, sup_log_t,
                    step_t=0.5, a_src=a_src_t, use_macro=True, slot_src_ids=src_ids_t,
                    **ab_kwargs,
                )
                self.assertTrue(torch.isfinite(out_ab["cand_logits"]).all())

            out_v1_noreg = model(
                static_t[:1], dyn_t[:1], state_t[:1], slot_mask[:1], conf_t[:1], sup_log_t[:1],
                step_t=0.5, a_src=a_src_t[:1, :1], use_macro=True, slot_src_ids=None,
                ablate_register=True,
            )
            self.assertTrue(torch.isfinite(out_v1_noreg["cand_logits"]).all())

            # Interpolated pos_emb when max_slots == 64
            l_big = 64
            st_big = torch.rand((3, l_big, CAND_POOL_SIZE, F_STATIC), device=device, dtype=torch.float32)
            st_big[..., 11] = 1.0
            dy_big = torch.randn((3, l_big, CAND_POOL_SIZE, F_DYN), device=device, dtype=torch.float32)
            sa_big = torch.full((3, l_big), -1, device=device, dtype=torch.long)
            sm_big = torch.ones((3, l_big), device=device, dtype=torch.bool)
            cf_big = torch.rand((3, l_big), device=device, dtype=torch.float32)
            sl_big = torch.rand((3, l_big), device=device, dtype=torch.float32)
            out_64 = model(
                st_big, dy_big, sa_big, sm_big, cf_big, sl_big,
                step_t=0.5, a_src=a_src_t[:3, :3], use_macro=True, slot_src_ids=None,
            )
            self.assertEqual(out_64["cand_logits"].shape, (3, l_big, CAND_POOL_SIZE))
            self.assertTrue(torch.isfinite(out_64["cand_logits"]).all())

        # Checkpoint save/load roundtrip via load_stage2_model
        with tempfile.TemporaryDirectory() as td:
            ckpt_file = os.path.join(td, "ctx.pt")
            torch.save(
                {"arch": "contextual", "config": cfg, "model_state": model.state_dict()},
                ckpt_file,
            )
            reloaded = load_stage2_model(ckpt_file, device=device)
            self.assertIsInstance(reloaded, ContextualShuntDiffuser)
            tw = reloaded.inspect_time_weights()
            self.assertEqual(len(tw["w_disc"]), 4)


if __name__ == "__main__":
    unittest.main()
