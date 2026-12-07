"""End-to-end Stage 1 + Stage 2 benchmark across 6 held-out Glottolog language families."""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from shunt_diffusion.align import SupportModel, build_book_episode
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
from shunt_diffusion.stage1_nonneural import decode_shunt_nonneural, decode_verse_only
from shunt_diffusion.stage2_infer import (
    decode_neural_micro_only,
    decode_neural_shunt,
    load_stage2_model,
)
from shunt_diffusion.stage2_train import get_device, train_stage2_model

VARIANT_ORDER = [
    ("1A_nonneural_verse", "Stage 1A: Non-neural verse-only"),
    ("1B_nonneural_shunt", "Stage 1B: Non-neural shunting"),
    ("2A_neural_micro", "Stage 2A: Neural micro-only"),
    ("2B_neural_shunt", "Stage 2B: Neural shunting"),
    ("2B_neural_shunt_fast", "Stage 2B+Fast: Neural shunt + FastIso/FastNat"),
]


def _mean_metrics(rows: List[Dict[str, Any]], keys: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and np.isfinite(r[k])]
        out[k] = float(np.mean(vals)) if vals else 0.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--out-dir", type=str, default="runs/shunt_diffusion")
    args = parser.parse_args()

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out_dir = os.path.join(root_dir, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    cache_path = os.path.join(out_dir, "cache", "train_episodes.pkl")
    ckpt_path = os.path.join(out_dir, "checkpoints", "shunt_diffuser.pt")

    if args.retrain or not os.path.exists(ckpt_path):
        train_info = train_stage2_model(
            checkpoint_path=ckpt_path,
            cache_path=cache_path,
            epochs=args.epochs,
            lr=1e-3,
            seed=42,
        )
    else:
        import torch

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        train_info = {
            "n_params": ckpt["n_params"],
            "device": str(get_device()),
            "history": ckpt["history"],
            "best_val_loss": min(h["val_loss"] for h in ckpt["history"]),
        }

    device = get_device()
    model = load_stage2_model(ckpt_path, device=device)

    vref_idx = load_vref_index()
    src_lines = load_corpus_lines(SOURCE_FILE)
    _, test_corpora = build_train_test_split(vref_idx)

    books = ["PHM", "1JN"]
    support_sizes = [1500, 250]

    all_records: List[Dict[str, Any]] = []
    traces_1jn_1500: Dict[str, Any] = {}
    sample_verses: List[Dict[str, Any]] = []

    t0 = time.time()
    for meta in test_corpora:
        tgt_lines = load_corpus_lines(meta.path)
        for n_sup in support_sizes:
            _, s_sup, t_sup = sample_support_pairs(
                vref_idx, src_lines, tgt_lines, n_support=n_sup, seed=42
            )
            sup = SupportModel(s_sup, t_sup, em_iters=5, top_k_ibm=24)

            with FastBridgeSession(s_sup, t_sup) as fb:
                for book in books:
                    vr, s_bk, t_bk = extract_book_verses(vref_idx, src_lines, tgt_lines, book)
                    ep = build_book_episode(sup, book, vr, s_bk, t_bk, use_gold_lengths=False)

                    res_1a = decode_verse_only(sup, ep)
                    res_1b = decode_shunt_nonneural(sup, ep, fast_bridge=fb)
                    res_2a = decode_neural_micro_only(model, sup, ep, device=device)
                    res_2b = decode_neural_shunt(
                        model, sup, ep, device=device, fast_bridge=None
                    )
                    res_2bf = decode_neural_shunt(
                        model, sup, ep, device=device, fast_bridge=fb
                    )

                    variant_results = {
                        "1A_nonneural_verse": res_1a,
                        "1B_nonneural_shunt": res_1b,
                        "2A_neural_micro": res_2a,
                        "2B_neural_shunt": res_2b,
                        "2B_neural_shunt_fast": res_2bf,
                    }

                    local_by_var = {}
                    eval_payload = []
                    for v_key, _ in VARIANT_ORDER:
                        r_obj = variant_results[v_key]
                        lm = compute_local_metrics(ep, sup, r_obj.state, t_sup)
                        local_by_var[v_key] = lm
                        eval_payload.append(
                            {
                                "name": v_key,
                                "sources": s_bk,
                                "clean_drafts": lm["clean_drafts"],
                                "references": t_bk,
                            }
                        )

                    fast_eval = fb.eval_drafts(eval_payload)
                    fast_by_var = {x["name"]: x for x in fast_eval}

                    for v_key, v_label in VARIANT_ORDER:
                        lm = local_by_var[v_key]
                        fm = fast_by_var[v_key]
                        rec = {
                            "iso": meta.iso,
                            "language": meta.language_name,
                            "family": meta.family_name,
                            "licence": meta.licence_type,
                            "book": book,
                            "n_support": n_sup,
                            "variant": v_key,
                            "variant_label": v_label,
                            "chrfAll": fm["chrfAll"],
                            "chrfFilled": fm["chrfFilled"],
                            "fastnatMean": fm["fastnatMean"],
                            "fastnatConformalP": fm["fastnatConformalP"],
                            "fastnatFlagged": fm["fastnatFlagged"],
                            "fastisoVerse": fm["fastisoVerse"],
                            "fastisoWin3": fm["fastisoWin3"],
                            "fastisoTransition": fm["fastisoTransition"],
                            "fastisoTermCons": fm["fastisoTermCons"],
                            "fastisoTermSplits": fm["fastisoTermSplits"],
                            "fastisoFlagged": fm["fastisoFlagged"],
                            "blank_rate": lm["blank_rate"],
                            "true_gap_rate": lm["true_gap_rate"],
                            "oov_blank_precision": lm["oov_blank_precision"],
                            "oov_blank_recall": lm["oov_blank_recall"],
                            "oov_blank_f1": lm["oov_blank_f1"],
                            "filled_token_precision": lm["filled_token_precision"],
                            "book_lex_entropy": lm["book_lex_entropy"],
                            "max_char4_jaccard_support": lm["max_char4_jaccard_support"],
                        }
                        all_records.append(rec)

                    if book == "1JN" and n_sup == 1500 and meta.iso in ("ceb", "arb", "hun"):
                        traces_1jn_1500[meta.iso] = {
                            "1B": [vars(x) for x in res_1b.trace],
                            "2B": [vars(x) for x in res_2b.trace],
                            "2B_fast": [vars(x) for x in res_2bf.trace],
                            "revisions_2B_fast": res_2bf.revision_examples[:8],
                        }

                    if book == "1JN" and meta.iso in ("ceb", "quc", "arb"):
                        # Grab 1JN 1:5 (index 4) or 1JN 4:8 (index ~72) for qualitative inspection
                        idx_sample = min(4, len(vr) - 1)
                        sample_verses.append(
                            {
                                "iso": meta.iso,
                                "family": meta.family_name,
                                "n_support": n_sup,
                                "vref": vr[idx_sample],
                                "source": s_bk[idx_sample],
                                "gold": t_bk[idx_sample],
                                "2A_micro": local_by_var["2A_neural_micro"]["annot_drafts"][idx_sample],
                                "2B_shunt_fast": local_by_var["2B_neural_shunt_fast"]["annot_drafts"][idx_sample],
                                "revisions": res_2bf.revision_examples[:5],
                            }
                        )

            print(f"Evaluated {meta.iso} ({meta.family_name}) N_support={n_sup} done.")

    eval_elapsed = time.time() - t0
    out_json = {
        "train_info": train_info,
        "eval_elapsed_sec": eval_elapsed,
        "records": all_records,
        "traces_1jn_1500": traces_1jn_1500,
        "sample_verses": sample_verses,
    }
    json_path = os.path.join(out_dir, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)

    # Write Markdown report
    report_path = os.path.join(out_dir, "benchmark_report.md")
    lines: List[str] = []
    lines.append("# Hierarchical Shunting Masked-Diffusion Benchmark Report")
    lines.append("")
    lines.append(
        f"- **Model:** `HierarchicalShuntDiffuser` ({train_info['n_params']:,} params, zero language-ID embeddings, device `{train_info.get('device')}`)"
    )
    lines.append(f"- **Best Validation Loss:** {train_info['best_val_loss']:.4f}")
    lines.append(f"- **Evaluation Runtime:** {eval_elapsed:.1f}s across 6 held-out Glottolog language families")
    lines.append(
        "- **Held-out Test Families (zero-shot):** Austronesian (`ceb`), Mayan (`quc`), Uralic (`hun`), Nilotic (`luo`), Afro-Asiatic (`arb`), Nuclear Trans New Guinea (`ena`)"
    )
    lines.append("- **Held-out Books:** `PHM` (25 verses), `1JN` (105 verses)")
    lines.append("")

    metric_cols = [
        "chrfAll",
        "fastnatMean",
        "fastisoWin3",
        "fastisoTermCons",
        "book_lex_entropy",
        "filled_token_precision",
        "blank_rate",
        "oov_blank_f1",
        "max_char4_jaccard_support",
    ]

    for book in books:
        for n_sup in support_sizes:
            lines.append(f"## Aggregate Across 6 Unseen Families — `{book}` (`N_support={n_sup}`)")
            lines.append("")
            lines.append(
                "| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 | Max4gJac |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for v_key, v_label in VARIANT_ORDER:
                sub = [
                    r
                    for r in all_records
                    if r["book"] == book and r["n_support"] == n_sup and r["variant"] == v_key
                ]
                m = _mean_metrics(sub, metric_cols)
                lines.append(
                    f"| {v_label} | {m['chrfAll']:.2f} | {m['fastnatMean']:.2f} | {m['fastisoWin3']:.2f} | "
                    f"{m['fastisoTermCons']:.3f} | {m['book_lex_entropy']:.3f} | {m['filled_token_precision']:.3f} | "
                    f"{100*m['blank_rate']:.1f}% | {m['oov_blank_f1']:.3f} | {m['max_char4_jaccard_support']:.3f} |"
                )
            lines.append("")

    lines.append("## Per-Language Breakdown — `1JN` (`N_support=1500`): Stage 2A Micro vs Stage 2B+Fast Shunt")
    lines.append("")
    lines.append(
        "| ISO | Family | 2A chrF++ | 2B+F chrF++ | 2A Win3 | 2B+F Win3 | 2A TermCons | 2B+F TermCons | 2A LexEnt↓ | 2B+F LexEnt↓ | 2B+F Blank% |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for meta in test_corpora:
        r2a = next(
            r
            for r in all_records
            if r["iso"] == meta.iso and r["book"] == "1JN" and r["n_support"] == 1500 and r["variant"] == "2A_neural_micro"
        )
        r2bf = next(
            r
            for r in all_records
            if r["iso"] == meta.iso and r["book"] == "1JN" and r["n_support"] == 1500 and r["variant"] == "2B_neural_shunt_fast"
        )
        lines.append(
            f"| `{meta.iso}` | {meta.family_name} | {r2a['chrfAll']:.2f} | {r2bf['chrfAll']:.2f} | "
            f"{r2a['fastisoWin3']:.2f} | {r2bf['fastisoWin3']:.2f} | {r2a['fastisoTermCons']:.3f} | "
            f"{r2bf['fastisoTermCons']:.3f} | {r2a['book_lex_entropy']:.3f} | {r2bf['book_lex_entropy']:.3f} | {100*r2bf['blank_rate']:.1f}% |"
        )
    lines.append("")

    if "ceb" in traces_1jn_1500:
        lines.append("## Shunting Round Trace (`ceb` `1JN`, `N_support=1500`, Stage 2B+Fast)")
        lines.append("")
        lines.append("| Round | Unmasked | Remasked | Blanks | Mean Token Entropy | Book Lex Entropy↓ | FastIso Splits | FastNat Flags |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tr in traces_1jn_1500["ceb"]["2B_fast"]:
            lines.append(
                f"| {tr['round_idx']} | {tr['unmasked_count']}/{tr['total_slots']} | {tr['remasked_count']} | "
                f"{tr['blank_count']} | {tr['mean_entropy']:.3f} | {tr['book_lex_entropy']:.3f} | "
                f"{tr['fastiso_term_splits']} | {tr['fastnat_span_flags']} |"
            )
        lines.append("")

    lines.append("## Qualitative 1 John Verse & Fill-in-the-Blank Examples")
    lines.append("")
    for sv in sample_verses:
        lines.append(f"### `{sv['iso']}` ({sv['family']}, `N_support={sv['n_support']}`) — {sv['vref']}")
        lines.append(f"- **Source (BSB):** {sv['source']}")
        lines.append(f"- **Gold:** {sv['gold']}")
        lines.append(f"- **Stage 2A (Micro-only):** {sv['2A_micro']}")
        lines.append(f"- **Stage 2B+Fast (Shunt):** {sv['2B_shunt_fast']}")
        if sv["revisions"]:
            rev_str = "; ".join(
                f"{rv['vref']}[{rv['src_tok']}]: `{rv['round1']}` -> `{rv['final']}`"
                for rv in sv["revisions"][:4]
            )
            lines.append(f"- **Sample Round-1 -> Final Revisions:** {rev_str}")
        lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {json_path} and {report_path}")


if __name__ == "__main__":
    main()
