"""Offline unit tests for constrained_translation.shunt_hybrid."""

from __future__ import annotations

import unittest

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

from constrained_translation.macro_speculator import MacroUnitIndex, _TrieCursor
from constrained_translation.shunt_hybrid import (
    ShuntHybridPlanner,
    ShuntPrunedBase,
    build_shunt_pruned_macro_index,
    compute_script_bpe_fertility,
    compute_surface_epistemic_metrics,
    compute_surface_term_consistency,
    format_shunt_guided_prompt,
    select_adaptive_hybrid_mode,
)


class _TinyCharWordTokenizer:
    """Minimal subword/char tokenizer for offline Stack B x Stack A tests."""

    def __init__(self) -> None:
        self.eos_token_id = 0
        self.pad_token_id = 1
        self._tok2id = {"<eos>": 0, "<pad>": 1, "\n": 2, " ": 3}
        self._id2tok = {0: "<eos>", 1: "<pad>", 2: "\n", 3: " "}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            # Keep 2-char chunks when repeated to simulate multi-token BPE words
            chunk = text[i : i + 2] if i + 2 <= len(text) and text[i : i + 2] != "  " else text[i]
            if chunk not in self._tok2id:
                tid = len(self._tok2id)
                self._tok2id[chunk] = tid
                self._id2tok[tid] = chunk
            ids.append(self._tok2id[chunk])
            i += len(chunk)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for tid in ids:
            if skip_special_tokens and tid in (0, 1, 2):
                continue
            out.append(self._id2tok.get(tid, ""))
        return "".join(out)


def _make_synthetic_corpus():
    pairs = [
        ("Paul a servant of Christ Jesus", "Pablo siervo de Cristo Jesús"),
        ("Grace to you and peace from God", "Gracia a vosotros y paz de Dios"),
        ("I thank my God always for you", "Doy gracias a mi Dios siempre por vosotros"),
        ("Your faith in the Lord Jesus", "Vuestra fe en el Señor Jesús"),
        ("The love of Christ constrains us", "El amor de Cristo nos constriñe"),
        ("Brother Philemon our beloved fellow worker", "Hermano Filemón nuestro amado colaborador"),
        ("God our Father gives us peace", "Dios nuestro Padre nos da paz"),
        ("Jesus is the Lord of peace", "Jesús es el Señor de paz"),
        ("Paul writes to the saints in grace", "Pablo escribe a los santos en gracia"),
        ("We pray for your faith and love", "Oramos por vuestra fe y amor"),
    ]
    # Duplicate with slight variation so EM + recurring term thresholds fire cleanly
    support_src = [s for s, _ in pairs] * 3
    support_tgt = [t for _, t in pairs] * 3
    test_vrefs = ["PHM 1:1", "PHM 1:2", "PHM 1:3", "PHM 1:4", "PHM 1:5", "PHM 1:6"]
    test_src = [
        "Paul a prisoner of Christ Jesus",
        "Grace to you and peace from God our Father",
        "I thank my God for your faith and love",
        "Philemon brother in Christ Jesus",
        "Your love in the Lord Jesus brings joy",
        "Peace from God and the Lord Jesus",
    ]
    return support_src, support_tgt, test_vrefs, test_src


class TestShuntHybridOffline(unittest.TestCase):
    def test_zero_leakage_plan_book(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        sup_src, sup_tgt, vrefs, test_src = _make_synthetic_corpus()
        planner = ShuntHybridPlanner(checkpoint_path=None, device="cpu", tok_mode="whole_word")
        plan, support = planner.plan_book(
            book="PHM",
            vrefs=vrefs,
            src_texts=test_src,
            support_src=sup_src,
            support_tgt=sup_tgt,
        )
        self.assertEqual(len(plan.shunt_clean_drafts), len(test_src))
        self.assertTrue(all(len(c) > 0 for c in plan.per_verse_candidates))
        self.assertGreater(len(plan.book_term_locks), 0)
        self.assertGreater(plan.planning_ms, 0.0)

    def test_shunt_pruned_trie_is_compact_and_licenses_locks(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        sup_src, sup_tgt, vrefs, test_src = _make_synthetic_corpus()
        # Add 25 extra distractor words only to support_tgt to verify pruning shrinks vocab!
        extra_distractors = [f"distractorword{k}" for k in range(40)]
        sup_src_aug = sup_src + ["unrelated noise " + str(k) for k in range(40)]
        sup_tgt_aug = sup_tgt + extra_distractors

        planner = ShuntHybridPlanner(checkpoint_path=None, device="cpu", tok_mode="whole_word")
        plan, _ = planner.plan_book(
            book="PHM",
            vrefs=vrefs,
            src_texts=test_src,
            support_src=sup_src_aug,
            support_tgt=sup_tgt_aug,
        )
        tok = _TinyCharWordTokenizer()
        full_idx = MacroUnitIndex.build_language_base(sup_tgt_aug, tok, use_sfl_skipgrams=False)
        pruned_base = ShuntPrunedBase.from_support(sup_tgt_aug, tok, zipf_core_k=10, base_index=full_idx)
        pruned_idx = build_shunt_pruned_macro_index(
            plan=plan,
            verse_idx=0,
            pruned_base=pruned_base,
            retrieved_target_texts=["Pablo siervo de Cristo Jesús"],
            tokenizer=tok,
            allow_epistemic_blanks=True,
        )

        # Pruned vocab must be strictly smaller than full support vocab
        self.assertLess(len(pruned_idx.attested_vocab), len(full_idx.attested_vocab))

        # Every locked term in verse 0 must be valid inside the pruned trie
        cur = _TrieCursor(active_trie=pruned_idx.trie_any, node_id=0, at_space_boundary=True)
        for _, tw in plan.per_verse_term_locks[0]:
            ids = tok.encode(tw)
            self.assertTrue(cur.is_valid_sequence(ids, pruned_idx), msg=f"Missing locked term {tw!r}")

        # Epistemic blank marker if present should also be licensed when allow_epistemic_blanks=True
        if plan.per_verse_blanks[0]:
            b_ids = tok.encode(plan.per_verse_blanks[0][0])
            self.assertTrue(cur.is_valid_sequence(b_ids, pruned_idx))

    def test_format_shunt_guided_prompt_preserves_translation_anchor(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        sup_src, sup_tgt, vrefs, test_src = _make_synthetic_corpus()
        planner = ShuntHybridPlanner(checkpoint_path=None, device="cpu", tok_mode="whole_word")
        plan, _ = planner.plan_book(
            book="PHM",
            vrefs=vrefs,
            src_texts=test_src,
            support_src=sup_src,
            support_tgt=sup_tgt,
        )
        base_prompt = (
            "Examples:\nEnglish: Hi\nTarget: Hola\n\n"
            "[Source]: Paul a prisoner of Christ Jesus\n"
            "[Translation]:"
        )
        guided = format_shunt_guided_prompt(base_prompt, plan, verse_idx=0)
        self.assertTrue(guided.endswith("[Translation]:"))
        self.assertIn("[Book glossary]:", guided)
        self.assertLess(guided.index("[Book glossary]:"), guided.index("[Translation]:"))

    def test_surface_term_consistency_rewards_consistent_terms(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        sup_src, sup_tgt, vrefs, test_src = _make_synthetic_corpus()
        planner = ShuntHybridPlanner(checkpoint_path=None, device="cpu", tok_mode="whole_word")
        _, support = planner.plan_book(
            book="PHM",
            vrefs=vrefs,
            src_texts=test_src,
            support_src=sup_src,
            support_tgt=sup_tgt,
        )
        consistent = [
            "Pablo prisionero de Cristo Jesús",
            "Gracia y paz de Dios Padre",
            "Doy gracias a Dios por fe y amor",
            "Filemón hermano en Cristo Jesús",
            "Amor en el Señor Jesús",
            "Paz de Dios y Señor Jesús",
        ]
        # Swap Dios/Jesús inconsistently across verses
        inconsistent = [
            "Pablo prisionero de Cristo Jesús",
            "Gracia y paz de Dios Padre",
            "Doy gracias a Señor por fe y amor",
            "Filemón hermano en Cristo Señor",
            "Amor en el Cristo Dios",
            "Paz de Señor y Cristo Dios",
        ]
        c_cons = compute_surface_term_consistency(test_src, consistent, support, min_verses=2)
        c_incons = compute_surface_term_consistency(test_src, inconsistent, support, min_verses=2)
        self.assertGreater(c_cons, c_incons)

    def test_vectorized_ibm1_matches_reference_em(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        import collections
        from shunt_diffusion.align import NULL_SRC, SupportModel

        sup_src, sup_tgt, _, _ = _make_synthetic_corpus()
        src_sents = [s.lower().split() for s in sup_src]
        tgt_sents = [t.lower().split() for t in sup_tgt]

        # Classic Python EM reference
        cooc = collections.defaultdict(set)
        for ss, ts in zip(src_sents, tgt_sents):
            for sw in [NULL_SRC] + list(set(ss)):
                cooc[sw].update(ts)
        tp = {sw: {tw: 1.0 / len(tws) for tw in tws} for sw, tws in cooc.items()}
        for _ in range(5):
            cnt = collections.defaultdict(lambda: collections.defaultdict(float))
            tot = collections.defaultdict(float)
            for ss, ts in zip(src_sents, tgt_sents):
                s_null = [NULL_SRC] + ss
                for tw in ts:
                    z = sum(tp[sw].get(tw, 0.0) for sw in s_null)
                    if z <= 1e-15:
                        continue
                    for sw in s_null:
                        c = tp[sw].get(tw, 0.0) / z
                        if c > 0:
                            cnt[sw][tw] += c
                            tot[sw] += c
            tp = {sw: {tw: v / tot[sw] for tw, v in mp.items()} for sw, mp in cnt.items() if tot[sw] > 1e-12}

        vec_res = SupportModel._fit_ibm1(src_sents, tgt_sents, em_iters=5, top_k=24)
        for sw, d_ref in tp.items():
            if sw == NULL_SRC:
                continue
            for tw, pv in d_ref.items():
                if pv > 1e-4:
                    self.assertAlmostEqual(vec_res[sw][tw], pv, places=9)

    def test_h2_lite_omits_draft_vocabulary(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        sup_src, sup_tgt, vrefs, test_src = _make_synthetic_corpus()
        planner = ShuntHybridPlanner(checkpoint_path=None, device="cpu", tok_mode="whole_word")
        plan, _ = planner.plan_book(
            book="PHM", vrefs=vrefs, src_texts=test_src, support_src=sup_src, support_tgt=sup_tgt
        )
        base_p = "[Source]: Paul\n[Translation]:"
        lite = format_shunt_guided_prompt(base_p, plan, verse_idx=0, include_draft_vocab=False)
        self.assertIn("[Book glossary]:", lite)
        self.assertNotIn("[Draft vocabulary]:", lite)
        self.assertTrue(lite.endswith("[Translation]:"))

    def test_adaptive_hybrid_router_decisions(self) -> None:
        self.assertEqual(select_adaptive_hybrid_mode(1.35, 1_500_000_000), "H2_lite")
        self.assertEqual(select_adaptive_hybrid_mode(3.40, 4_000_000_000), "H2_lite")
        self.assertEqual(select_adaptive_hybrid_mode(3.40, 1_500_000_000), "H2")
        tok = _TinyCharWordTokenizer()
        fert = compute_script_bpe_fertility(["hola mundo"], tok)
        self.assertGreater(fert, 1.0)

    def test_epistemic_prompt_and_metrics(self) -> None:
        if not _HAS_TORCH:
            self.skipTest("torch not installed")
        sup_src, sup_tgt, vrefs, test_src = _make_synthetic_corpus()
        planner = ShuntHybridPlanner(checkpoint_path=None, device="cpu", tok_mode="whole_word")
        plan, support = planner.plan_book(
            book="PHM", vrefs=vrefs, src_texts=test_src, support_src=sup_src, support_tgt=sup_tgt
        )
        # Ensure epistemic blank line gets added when include_epistemic_blanks=True & blanks exist
        plan.per_verse_blanks[0] = ["[___:philemon]"]
        ep_prompt = format_shunt_guided_prompt(
            "[Source]: x\n[Translation]:",
            plan,
            verse_idx=0,
            include_epistemic_blanks=True,
        )
        self.assertIn("[Unknown concepts", ep_prompt)
        self.assertIn("[___:philemon]", ep_prompt)

        sup_surf = {w for ln in sup_tgt for w in ln.split()}
        em = compute_surface_epistemic_metrics(
            ["Paul to Epaphras", "Grace and peace"],
            ["Pablo a [___:epaphras]", "Gracia y paz"],
            ["Pablo a Epafras", "Gracia y paz"],
            support,
            support_surface_vocab=sup_surf,
        )
        self.assertEqual(em["total_blanks_emitted"], 1)
        self.assertEqual(em["oov_blank_precision"], 1.0)
        self.assertEqual(em["oov_blank_f1"], 1.0)
        self.assertEqual(em["clean_hyp_texts"][0], "Pablo a")


if __name__ == "__main__":
    unittest.main()
