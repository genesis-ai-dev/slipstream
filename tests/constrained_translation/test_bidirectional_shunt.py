"""Offline + FastBridge tests for constrained_translation.bidirectional_shunt."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import unittest

from constrained_translation.bidirectional_shunt import (
    bidirectional_shunt_book,
    build_upgraded_shunt_plan,
    ensemble_book_candidates,
    format_reshunt_prompt,
)
from constrained_translation.shunt_hybrid import ShuntBookPlan, ShuntPrunedBase


class _MockTokenizer:
    eos_token_id = 0
    pad_token_id = 1

    def __init__(self) -> None:
        self._tok2id = {"<eos>": 0, "<pad>": 1, " ": 2}
        self._id2tok = {0: "<eos>", 1: "<pad>", 2: " "}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for ch in text:
            if ch not in self._tok2id:
                tid = len(self._tok2id)
                self._tok2id[ch] = tid
                self._id2tok[tid] = ch
            out.append(self._tok2id[ch])
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._id2tok.get(i, "") for i in ids if not (skip_special_tokens and i in (0, 1)))


@dataclass
class _MockDecRes:
    text: str
    tokens_generated: int = 4


@dataclass
class _MockBatchRes:
    results: list[_MockDecRes]


class _MockDecoder:
    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.calls: list[list[str]] = []

    def decode_batch(self, prompts, indices, **kwargs):
        self.calls.append(list(prompts))
        return _MockBatchRes([_MockDecRes(r) for r in self._responses])


class _MockSupportModel:
    def __init__(self) -> None:
        self.src_idf = {"grace": 3.0, "peace": 3.0, "lord": 3.0, "paul": 2.5}
        self.default_src_idf = 2.0
        self.t_s2t = {
            "grace": {"gracia": 0.9, "favor": 0.2},
            "peace": {"paz": 0.9},
            "lord": {"senor": 0.85},
            "paul": {"pablo": 0.9},
        }


class _MockFastBridge:
    def __init__(self, reject_loop: bool = False) -> None:
        self.reject_loop = reject_loop

    def shunt_feedback(self, sources, drafts):
        return {
            "flaggedVerses": [0, 1],
            "boundaryShiftIndices": [0],  # verse 0 is a harmless boundary shift -> excluded
            "shuntedVerseScores": [0.2, -1.5, 0.8],
            "termSplits": [
                {
                    "sourceWord": "grace",
                    "dominantTarget": "gracia",
                    "formCounts": {"gracia": 3, "favor": 1},
                    "verseIndices": [0, 2],
                    "missingIndices": [1],
                }
            ],
            "spanFlags": [
                {"conformalP": 0.4, "flags": []},
                {"conformalP": 0.02, "flags": [{"kind": "repeat_loop", "token": "x", "tokenIndex": 0, "score": -2.0}]},
                {"conformalP": 0.6, "flags": []},
            ],
            "isoSpans": [
                {"missingTerms": []},
                {"missingTerms": [{"sourceTerm": "grace", "expectedTarget": "gracia"}]},
                {"missingTerms": []},
            ],
        }

    def score_candidates(self, sources, cands_per_verse, **kwargs):
        out = []
        for cands in cands_per_verse:
            iso = []
            nat = []
            for c in cands:
                is_loop = "loop loop loop" in c
                iso.append(
                    {
                        "total": -1.0 if is_loop else (1.5 if "gracia" in c else 0.2),
                        "residual": -1.0 if is_loop else (1.4 if "gracia" in c else 0.1),
                        "conformalP": 0.7,
                        "diagnostics": ["repeat"] if is_loop else [],
                    }
                )
                nat.append(
                    {
                        "total": -2.0 if is_loop else (1.2 if "gracia" in c else 0.3),
                        "conformalP": 0.01 if is_loop else 0.6,
                        "loopPenalty": -3.6 if is_loop else 0.0,
                        "diagnostics": ["contiguous_repeat_loop"] if is_loop else [],
                    }
                )
            best_i = max(range(len(cands)), key=lambda i: iso[i]["residual"])
            out.append(
                {
                    "iso": iso,
                    "nat": nat,
                    "mbrScores": [0.5] * len(cands),
                    "e1IsoMbrText": cands[best_i],
                    "e1IsoMbrIdx": best_i,
                    "e2StitchText": cands[best_i],
                    "e2EditsApplied": 0,
                    "stitchedIso": None,
                    "stitchedNat": None,
                }
            )
        return out

    def score_window3(self, triplets):
        return [0.8 if any("gracia" in d for d in dr) else 0.1 for _, dr in triplets]


def _make_plan() -> ShuntBookPlan:
    return ShuntBookPlan(
        book="PHM",
        vrefs=["PHM 1:1", "PHM 1:2", "PHM 1:3"],
        src_texts=["Grace from God", "Grace and peace", "Lord of grace"],
        shunt_clean_drafts=["gracia de dios", "favor y paz", "senor de gracia"],
        shunt_annot_drafts=["gracia de dios", "favor y paz", "senor de gracia"],
        per_verse_candidates=[["gracia", "de", "dios"], ["favor", "y", "paz"], ["senor", "de", "gracia"]],
        per_verse_picked_words=[["gracia", "dios"], ["favor", "paz"], ["senor", "gracia"]],
        per_verse_blanks=[[], [], []],
        book_term_locks={"peace": "paz"},
        per_verse_term_locks=[[], [("peace", "paz")], []],
        planning_ms=10.0,
        book_lex_entropy=0.2,
        blank_rate=0.0,
    )


class TestBidirectionalShuntOffline(unittest.TestCase):
    def test_build_upgraded_plan_excludes_boundary_shift_and_upgrades_locks(self) -> None:
        plan = _make_plan()
        fb = _MockFastBridge().shunt_feedback(plan.src_texts, plan.shunt_clean_drafts)
        flagged, up_plan, locks, missing = build_upgraded_shunt_plan(
            plan,
            fb,
            plan.shunt_clean_drafts,
            {"gracia", "paz", "dios", "senor", "favor"},
        )
        # Verse 0 is in boundaryShiftIndices (with no hard FastNat flag), so excluded; verse 1 stays flagged
        self.assertEqual(flagged, [1])
        self.assertEqual(up_plan.book_term_locks.get("grace"), "gracia")
        self.assertIn(("grace", "gracia"), locks[1])
        self.assertIn("gracia", missing[1])

        p_reshunt = format_reshunt_prompt(
            "[Source]: Grace and peace\n[Translation]:",
            up_plan,
            1,
            missing_terms=missing[1],
            prev_clean_pair=(plan.src_texts[0], plan.shunt_clean_drafts[0]),
        )
        self.assertIn("[Previous clean verse]:", p_reshunt)
        self.assertIn("[Missing key terms]: gracia", p_reshunt)
        self.assertTrue(p_reshunt.endswith("[Translation]:"))

    def test_bidirectional_shunt_monotonic_accept_and_reject_loop(self) -> None:
        plan = _make_plan()
        tok = _MockTokenizer()
        sup_tgt = ["gracia de dios", "paz de dios", "senor de gracia", "favor"]
        pruned_base = ShuntPrunedBase.from_support(sup_tgt, tok, zipf_core_k=20)
        prompts = [f"[Source]: {s}\n[Translation]:" for s in plan.src_texts]
        ex = [["gracia de dios"]] * 3
        fb = _MockFastBridge()

        # Case 1: healthier candidate accepted
        dec_good = _MockDecoder(["gracia y paz"])
        res_good = bidirectional_shunt_book(
            decoder=dec_good,
            plan=plan,
            pruned_base=pruned_base,
            base_prompts=prompts,
            initial_drafts=plan.shunt_clean_drafts,
            sources=plan.src_texts,
            ex_targets_per_verse=ex,
            fast_bridge=fb,
            tokenizer=tok,
            support_vocab=set(" ".join(sup_tgt).split()),
        )
        self.assertEqual(res_good.accepted_indices, [1])
        self.assertEqual(res_good.final_drafts[1], "gracia y paz")

        # Case 2: repeat loop candidate rejected monotonically
        dec_loop = _MockDecoder(["loop loop loop"])
        res_bad = bidirectional_shunt_book(
            decoder=dec_loop,
            plan=plan,
            pruned_base=pruned_base,
            base_prompts=prompts,
            initial_drafts=plan.shunt_clean_drafts,
            sources=plan.src_texts,
            ex_targets_per_verse=ex,
            fast_bridge=fb,
            tokenizer=tok,
            support_vocab=set(" ".join(sup_tgt).split()),
        )
        self.assertEqual(res_bad.accepted_indices, [])
        self.assertEqual(res_bad.final_drafts[1], "favor y paz")

    def test_ensemble_book_candidates_e1_through_e4(self) -> None:
        plan = _make_plan()
        fb = _MockFastBridge()
        sup = _MockSupportModel()
        ens = ensemble_book_candidates(
            sources=plan.src_texts,
            candidate_books_by_name={
                "armA": ["gracia de dios", "favor y paz", "senor de gracia"],
                "armB": ["dios favor", "gracia y paz", "senor favor"],
                "arm_loop": ["loop loop loop", "loop loop loop", "loop loop loop"],
            },
            fast_bridge=fb,
            support_model=sup,
        )
        self.assertEqual(set(ens.books.keys()), {"E1_iso_mbr", "E2_iso_stitch", "E3_joint_iso_nat", "E4_passage_shunted"})
        self.assertEqual(ens.books["E4_passage_shunted"][1], "gracia y paz")
        self.assertEqual(ens.books["E4_passage_shunted"][2], "senor de gracia")

    def test_live_fastbridge_new_commands_if_available(self) -> None:
        root = Path(__file__).resolve().parents[2]
        fastnat_ok = (Path.home() / "frontierrnd" / "fastnat" / "dist" / "index.js").exists()
        fastiso_ok = (Path.home() / "frontierrnd" / "translation-consistency" / "dist" / "index.js").exists()
        if not (shutil.which("node") and fastnat_ok and fastiso_ok):
            self.skipTest("FastNat/FastIso Node WASM dist not available locally")
        from shunt_diffusion.fast_bridge import FastBridgeSession

        sup_s = [
            "Paul a servant of Christ Jesus",
            "Grace to you and peace from God",
            "I thank my God always for you",
            "Your faith in the Lord Jesus",
            "The love of Christ constrains us",
            "God our Father gives us peace",
            "Jesus is the Lord of peace",
            "We pray for your faith and love",
        ] * 3
        sup_t = [
            "Pablo siervo de Cristo Jesus",
            "Gracia a vosotros y paz de Dios",
            "Doy gracias a mi Dios siempre por vosotros",
            "Vuestra fe en el Senor Jesus",
            "El amor de Cristo nos constrine",
            "Dios nuestro Padre nos da paz",
            "Jesus es el Senor de paz",
            "Oramos por vuestra fe y amor",
        ] * 3
        with FastBridgeSession(sup_s, sup_t) as sess:
            fb = sess.shunt_feedback(
                ["Grace and peace from God", "Lord Jesus gives grace"],
                ["Gracia y paz de Dios", "Senor Jesus da gracia"],
            )
            self.assertIn("shuntedVerseScores", fb)
            self.assertIn("isoSpans", fb)
            sc = sess.score_candidates(
                ["Grace and peace from God"],
                [["Gracia y paz de Dios", "Favor y guerra"]],
            )
            self.assertEqual(len(sc), 1)
            self.assertIn("e2StitchText", sc[0])
            w3 = sess.score_window3(
                [(["Grace and peace", "Lord Jesus"], ["Gracia y paz", "Senor Jesus"])]
            )
            self.assertEqual(len(w3), 1)


if __name__ == "__main__":
    unittest.main()
