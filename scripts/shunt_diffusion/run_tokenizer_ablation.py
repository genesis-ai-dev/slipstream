"""Controlled ablation benchmark: Whole-Word (T0) vs Morpheme+Group (T1) vs SFL Skip-Pheme (T2)."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from shunt_diffusion.align import BLANK_IDX, SupportModel, build_book_episode
from shunt_diffusion.data import (
    SOURCE_FILE,
    build_train_test_split,
    extract_book_verses,
    load_corpus_lines,
    load_vref_index,
    sample_support_pairs,
)
from shunt_diffusion.fast_bridge import FastBridgeSession
from shunt_diffusion.metrics import compute_local_metrics
from shunt_diffusion.sfl_tokenizer import SFLTokenizer
from shunt_diffusion.stage1_nonneural import decode_shunt_nonneural
from shunt_diffusion.stage2_infer import decode_neural_shunt, load_stage2_model
from shunt_diffusion.stage2_train import get_device

TOK_MODES = [
    ("whole_word", "T0: Whole-Word", 40),
    ("morph_group", "T1: Morpheme + SFL Group", 64),
    ("sfl_skippheme", "T2: T1 + Word/Clause Skip-Phemes", 64),
]


def main() -> None:
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out_dir = os.path.join(root_dir, "runs", "shunt_diffusion")
    ckpt_path = os.path.join(out_dir, "checkpoints_10x", "ckpt_5x.pt")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(out_dir, "checkpoints", "shunt_diffuser.pt")
    device = get_device()
    model_5x = load_stage2_model(ckpt_path, device=device)

    vref_idx = load_vref_index()
    src_lines = load_corpus_lines(SOURCE_FILE)
    _, test_corpora = build_train_test_split(vref_idx)

    support_sizes = [1500, 250]
    intrinsic_rows: List[Dict[str, Any]] = []
    e2e_rows: List[Dict[str, Any]] = []
    examples: List[Dict[str, Any]] = []
    discovered_samples: Dict[str, Any] = {}

    t0_all = time.time()
    for meta in test_corpora:
        tgt_lines = load_corpus_lines(meta.path)
        for n_sup in support_sizes:
            _, s_sup, t_sup = sample_support_pairs(
                vref_idx, src_lines, tgt_lines, n_support=n_sup, seed=42
            )
            vr, s_1jn, t_1jn = extract_book_verses(vref_idx, src_lines, tgt_lines, "1JN")
            t0_ref_tok = SFLTokenizer(mode="whole_word")

            with FastBridgeSession(s_sup, t_sup) as fb:
                eval_payload: List[Dict[str, Any]] = []
                pending_meta: List[Dict[str, Any]] = []
                verse_snapshots: Dict[str, str] = {}

                for tok_mode, tok_label, max_slots in TOK_MODES:
                    s_tok = SFLTokenizer.fit(s_sup, mode=tok_mode)
                    t_tok = SFLTokenizer.fit(t_sup, mode=tok_mode)
                    sup = SupportModel(
                        s_sup,
                        t_sup,
                        em_iters=5,
                        top_k_ibm=24,
                        src_tokenizer=s_tok,
                        tgt_tokenizer=t_tok,
                    )

                    # Intrinsic metrics on gold 1JN
                    ep_gold = build_book_episode(
                        sup,
                        "1JN",
                        vr,
                        s_1jn,
                        t_1jn,
                        use_gold_lengths=True,
                        max_slots=max_slots,
                    )
                    assert ep_gold.gold_labels is not None and ep_gold.is_true_oov is not None
                    valid = ep_gold.gold_labels >= 0
                    pool_cov = float((ep_gold.gold_labels[valid] < BLANK_IDX).mean())
                    oov_rate = float(ep_gold.is_true_oov[valid].mean())
                    src_lens = [len(s_tok.encode(s)) for s in s_1jn]
                    tgt_lens = [len(t_tok.encode(t)) for t in t_1jn]
                    fert = float(np.sum(tgt_lens) / max(1, np.sum(src_lens)))

                    exact_rt = 0
                    for t_line in t_1jn:
                        if t_tok.detokenize(t_tok.encode(t_line)) == " ".join(t0_ref_tok.encode(t_line)):
                            exact_rt += 1

                    st = t_tok.summary_stats()
                    intrinsic_rows.append(
                        {
                            "iso": meta.iso,
                            "family": meta.family_name,
                            "n_support": n_sup,
                            "tok_mode": tok_mode,
                            "tok_label": tok_label,
                            "oov_rate": oov_rate,
                            "pool_coverage": pool_cov,
                            "avg_tgt_len": float(np.mean(tgt_lens)),
                            "fertility_ratio": fert,
                            "fertility_skew": abs(1.0 - fert),
                            "roundtrip_exact": exact_rt / max(1, len(t_1jn)),
                            "num_morphemes": st["num_prefixes"] + st["num_suffixes"],
                            "num_groups": st["num_groups"],
                            "num_circumfixes": st["num_circumfixes"],
                            "num_skeletons": st["num_skeletons"],
                            "num_clause_frames": st["num_clause_frames"],
                        }
                    )
                    if n_sup == 1500 and tok_mode == "sfl_skippheme":
                        discovered_samples[meta.iso] = {"family": meta.family_name, **st}

                    # End-to-end decoding (predicted lengths)
                    ep_pred = build_book_episode(
                        sup,
                        "1JN",
                        vr,
                        s_1jn,
                        t_1jn,
                        use_gold_lengths=False,
                        max_slots=max_slots,
                    )
                    res_1b = decode_shunt_nonneural(sup, ep_pred, fast_bridge=fb)
                    res_2bf = decode_neural_shunt(
                        model=model_5x, support=sup, episode=ep_pred, device=device, fast_bridge=fb
                    )

                    for dec_key, dec_label, res_obj in (
                        ("stage1B", "Stage 1B (Non-neural shunt)", res_1b),
                        ("stage2B_5x", "Stage 2B+Fast (5x zero-shot)", res_2bf),
                    ):
                        lm = compute_local_metrics(ep_pred, sup, res_obj.state, t_sup)
                        name = f"{tok_mode}__{dec_key}"
                        eval_payload.append(
                            {
                                "name": name,
                                "sources": s_1jn,
                                "clean_drafts": lm["clean_drafts"],
                                "references": t_1jn,
                            }
                        )
                        pending_meta.append(
                            {
                                "name": name,
                                "iso": meta.iso,
                                "family": meta.family_name,
                                "n_support": n_sup,
                                "tok_mode": tok_mode,
                                "tok_label": tok_label,
                                "decoder": dec_key,
                                "decoder_label": dec_label,
                                "local": lm,
                            }
                        )
                        if dec_key == "stage2B_5x":
                            verse_snapshots[tok_mode] = lm["annot_drafts"][min(4, len(vr) - 1)]

                fast_res = {x["name"]: x for x in fb.eval_drafts(eval_payload)}
                for pm in pending_meta:
                    fm = fast_res[pm["name"]]
                    lm = pm["local"]
                    e2e_rows.append(
                        {
                            "iso": pm["iso"],
                            "family": pm["family"],
                            "n_support": pm["n_support"],
                            "tok_mode": pm["tok_mode"],
                            "tok_label": pm["tok_label"],
                            "decoder": pm["decoder"],
                            "decoder_label": pm["decoder_label"],
                            "chrfAll": fm["chrfAll"],
                            "fastnatMean": fm["fastnatMean"],
                            "fastisoWin3": fm["fastisoWin3"],
                            "fastisoTermCons": fm["fastisoTermCons"],
                            "book_lex_entropy": lm["book_lex_entropy"],
                            "blank_rate": lm["blank_rate"],
                            "oov_blank_f1": lm["oov_blank_f1"],
                        }
                    )

                if n_sup == 1500 and meta.iso in ("ceb", "quc", "hun", "arb"):
                    idx_s = min(4, len(vr) - 1)
                    examples.append(
                        {
                            "iso": meta.iso,
                            "family": meta.family_name,
                            "vref": vr[idx_s],
                            "source": s_1jn[idx_s],
                            "gold": t_1jn[idx_s],
                            **verse_snapshots,
                        }
                    )

            print(f"Tokenizer ablation finished {meta.iso} ({meta.family_name}) N_support={n_sup}")

    elapsed = time.time() - t0_all
    out_dir = os.path.join(root_dir, "runs", "shunt_diffusion")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "tokenizer_ablation_results.json")
    report_path = os.path.join(out_dir, "tokenizer_ablation_report.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "elapsed_sec": elapsed,
                "intrinsic": intrinsic_rows,
                "e2e": e2e_rows,
                "discovered_samples": discovered_samples,
                "examples": examples,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Write report
    lines: List[str] = []
    lines.append("# SFL Multi-Rank & Skip-Pheme Tokenizer Ablation Report (`1JN`, 6 Unseen Families)")
    lines.append("")
    lines.append(f"- **Runtime:** {elapsed:.1f}s | **Neural Checkpoint:** `{os.path.basename(ckpt_path)}` (zero-shot, NOT retrained on T1/T2 units)")
    lines.append("")

    for n_sup in support_sizes:
        lines.append(f"## 1. Intrinsic Sparsity & Pool Coverage (`N_support={n_sup}`)")
        lines.append("")
        lines.append("| Tokenizer | OOV Rate↓ | Pool Cov (C=48)↑ | Avg Len | Fertility Skew↓ | RoundTrip | #Morph | #Groups | #Circ | #Skel | #Frames |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tok_mode, tok_label, _ in TOK_MODES:
            sub = [r for r in intrinsic_rows if r["n_support"] == n_sup and r["tok_mode"] == tok_mode]
            m = {k: float(np.mean([r[k] for r in sub])) for k in ("oov_rate","pool_coverage","avg_tgt_len","fertility_skew","roundtrip_exact","num_morphemes","num_groups","num_circumfixes","num_skeletons","num_clause_frames")}
            lines.append(
                f"| {tok_label} | {100*m['oov_rate']:.2f}% | {100*m['pool_coverage']:.1f}% | "
                f"{m['avg_tgt_len']:.1f} | {m['fertility_skew']:.3f} | {100*m['roundtrip_exact']:.1f}% | "
                f"{m['num_morphemes']:.0f} | {m['num_groups']:.0f} | {m['num_circumfixes']:.0f} | "
                f"{m['num_skeletons']:.0f} | {m['num_clause_frames']:.0f} |"
            )
        lines.append("")

    lines.append("## 2. Per-Language OOV Rate (`N_support=1500`) — `T0` vs `T1` vs `T2`")
    lines.append("")
    lines.append("| ISO | Family | T0 OOV↓ | T1 OOV↓ | T2 OOV↓ | T0 Cov↑ | T2 Cov↑ | T2 Sample Skip-Phemes & Frames |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|")
    for meta in test_corpora:
        r0 = next(r for r in intrinsic_rows if r["iso"] == meta.iso and r["n_support"] == 1500 and r["tok_mode"] == "whole_word")
        r1 = next(r for r in intrinsic_rows if r["iso"] == meta.iso and r["n_support"] == 1500 and r["tok_mode"] == "morph_group")
        r2 = next(r for r in intrinsic_rows if r["iso"] == meta.iso and r["n_support"] == 1500 and r["tok_mode"] == "sfl_skippheme")
        ds = discovered_samples[meta.iso]
        samp = f"circ={ds['sample_circumfixes'][:2]} tpl={ds['sample_templates'][:2]} frm={ds['sample_clause_frames'][:2]}"
        lines.append(
            f"| `{meta.iso}` | {meta.family_name} | {100*r0['oov_rate']:.1f}% | {100*r1['oov_rate']:.1f}% | {100*r2['oov_rate']:.1f}% | "
            f"{100*r0['pool_coverage']:.1f}% | {100*r2['pool_coverage']:.1f}% | `{samp}` |"
        )
    lines.append("")

    for n_sup in support_sizes:
        lines.append(f"## 3. End-to-End Surface Translation Quality (`1JN`, `N_support={n_sup}`)")
        lines.append("")
        lines.append("| Decoder | Tokenizer | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | Blank% | OOV Blank F1 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for dec_key, dec_label in (("stage1B", "Stage 1B"), ("stage2B_5x", "Stage 2B+Fast (5x)")):
            for tok_mode, tok_label, _ in TOK_MODES:
                sub = [r for r in e2e_rows if r["n_support"] == n_sup and r["decoder"] == dec_key and r["tok_mode"] == tok_mode]
                m = {k: float(np.mean([r[k] for r in sub])) for k in ("chrfAll","fastnatMean","fastisoWin3","fastisoTermCons","book_lex_entropy","blank_rate","oov_blank_f1")}
                lines.append(
                    f"| {dec_label} | {tok_label} | {m['chrfAll']:.2f} | {m['fastnatMean']:.2f} | "
                    f"{m['fastisoWin3']:.2f} | {m['fastisoTermCons']:.3f} | {m['book_lex_entropy']:.3f} | "
                    f"{100*m['blank_rate']:.1f}% | {m['oov_blank_f1']:.3f} |"
                )
        lines.append("")

    lines.append("## 4. Per-Language End-to-End `Stage 2B+Fast (5x)` (`1JN`, `N_support=1500`): `T0` vs `T1` vs `T2`")
    lines.append("")
    lines.append("| ISO | Family | T0 chrF++ | T1 chrF++ | T2 chrF++ | T0 FastNat | T2 FastNat | T0 Win3 | T2 Win3 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for meta in test_corpora:
        r0 = next(r for r in e2e_rows if r["iso"] == meta.iso and r["n_support"] == 1500 and r["decoder"] == "stage2B_5x" and r["tok_mode"] == "whole_word")
        r1 = next(r for r in e2e_rows if r["iso"] == meta.iso and r["n_support"] == 1500 and r["decoder"] == "stage2B_5x" and r["tok_mode"] == "morph_group")
        r2 = next(r for r in e2e_rows if r["iso"] == meta.iso and r["n_support"] == 1500 and r["decoder"] == "stage2B_5x" and r["tok_mode"] == "sfl_skippheme")
        lines.append(
            f"| `{meta.iso}` | {meta.family_name} | {r0['chrfAll']:.2f} | {r1['chrfAll']:.2f} | {r2['chrfAll']:.2f} | "
            f"{r0['fastnatMean']:.2f} | {r2['fastnatMean']:.2f} | {r0['fastisoWin3']:.2f} | {r2['fastisoWin3']:.2f} |"
        )
    lines.append("")

    lines.append("## 5. Qualitative `1JN 1:5` Outputs (`Stage 2B+Fast 5x`, `N_support=1500`)")
    lines.append("")
    for ex in examples:
        lines.append(f"### `{ex['iso']}` ({ex['family']}) — {ex['vref']}")
        lines.append(f"- **Source:** {ex['source']}")
        lines.append(f"- **Gold:** {ex['gold']}")
        lines.append(f"- **T0 (Whole-Word):** {ex.get('whole_word', '')}")
        lines.append(f"- **T1 (Morpheme+Group):** {ex.get('morph_group', '')}")
        lines.append(f"- **T2 (SFL Skip-Pheme):** {ex.get('sfl_skippheme', '')}")
        lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {json_path} and {report_path}")


if __name__ == "__main__":
    main()
