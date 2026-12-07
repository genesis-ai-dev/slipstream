"""Head-to-head benchmark: Pooled Macro (`HierarchicalShuntDiffuser`) vs Unflattened Contextual Cross-Attn (`ContextualShuntDiffuser`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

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
from shunt_diffusion.stage2_infer import (
    decode_neural_micro_only,
    decode_neural_shunt,
    load_stage2_model,
)
from shunt_diffusion.stage2_train import get_device, train_stage2_model

VARIANT_ORDER = [
    ("pooled_2A", "Pooled 2A: Micro-only"),
    ("pooled_2B", "Pooled 2B: Pooled Macro Shunt"),
    ("pooled_2BF", "Pooled 2B+Fast: Pooled + FastIso/FastNat"),
    ("ctx_2A", "Contextual 2A: Micro-only"),
    ("ctx_2B", "Contextual 2B: Cross-Attn Shunt"),
    ("ctx_2BF", "Contextual 2B+Fast: Cross-Attn + FastIso/FastNat"),
]


def _mean_metrics(rows: List[Dict[str, Any]], keys: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and np.isfinite(r[k])]
        out[k] = float(np.mean(vals)) if vals else 0.0
    return out


def _ckpt_meta(ckpt_path: str, device: torch.device, arch: str) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hist = ckpt.get("history") or []
    best_val = min((float(h["val_loss"]) for h in hist), default=0.0)
    return {
        "arch": ckpt.get("arch", arch),
        "n_params": int(ckpt.get("n_params", 0)),
        "device": str(device),
        "best_val_loss": best_val,
        "history": hist,
    }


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
    pooled_ckpt = os.path.join(out_dir, "checkpoints", "pooled_shunt_diffuser_f8.pt")
    ctx_ckpt = os.path.join(out_dir, "checkpoints", "contextual_shunt_diffuser.pt")

    device = get_device()
    if args.retrain or not os.path.exists(pooled_ckpt):
        pooled_train_info = train_stage2_model(
            checkpoint_path=pooled_ckpt,
            cache_path=cache_path,
            epochs=args.epochs,
            lr=1e-3,
            seed=42,
            arch="pooled",
        )
    else:
        pooled_train_info = _ckpt_meta(pooled_ckpt, device, "pooled")

    if args.retrain or not os.path.exists(ctx_ckpt):
        ctx_train_info = train_stage2_model(
            checkpoint_path=ctx_ckpt,
            cache_path=cache_path,
            epochs=args.epochs,
            lr=1e-3,
            seed=42,
            arch="contextual",
        )
    else:
        ctx_train_info = _ckpt_meta(ctx_ckpt, device, "contextual")

    pooled_model = load_stage2_model(pooled_ckpt, device=device)
    ctx_model = load_stage2_model(ctx_ckpt, device=device)
    time_weights = (
        ctx_model.inspect_time_weights((1.0, 0.7, 0.4, 0.1))
        if hasattr(ctx_model, "inspect_time_weights")
        else {}
    )

    vref_idx = load_vref_index()
    src_lines = load_corpus_lines(SOURCE_FILE)
    _, test_corpora = build_train_test_split(vref_idx)

    books = ["PHM", "1JN"]
    support_sizes = [1500, 250]
    all_records: List[Dict[str, Any]] = []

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

                    variant_results = {
                        "pooled_2A": decode_neural_micro_only(pooled_model, sup, ep, device=device),
                        "pooled_2B": decode_neural_shunt(
                            pooled_model, sup, ep, device=device, fast_bridge=None
                        ),
                        "pooled_2BF": decode_neural_shunt(
                            pooled_model, sup, ep, device=device, fast_bridge=fb
                        ),
                        "ctx_2A": decode_neural_micro_only(ctx_model, sup, ep, device=device),
                        "ctx_2B": decode_neural_shunt(
                            ctx_model, sup, ep, device=device, fast_bridge=None
                        ),
                        "ctx_2BF": decode_neural_shunt(
                            ctx_model, sup, ep, device=device, fast_bridge=fb
                        ),
                    }

                    local_by_var = {}
                    eval_payload = []
                    for v_key, _ in VARIANT_ORDER:
                        lm = compute_local_metrics(ep, sup, variant_results[v_key].state, t_sup)
                        local_by_var[v_key] = lm
                        eval_payload.append(
                            {
                                "name": v_key,
                                "sources": s_bk,
                                "clean_drafts": lm["clean_drafts"],
                                "references": t_bk,
                            }
                        )

                    fast_by_var = {x["name"]: x for x in fb.eval_drafts(eval_payload)}

                    for v_key, v_label in VARIANT_ORDER:
                        lm = local_by_var[v_key]
                        fm = fast_by_var[v_key]
                        all_records.append(
                            {
                                "iso": meta.iso,
                                "language": meta.language_name,
                                "family": meta.family_name,
                                "book": book,
                                "n_support": n_sup,
                                "variant": v_key,
                                "variant_label": v_label,
                                "chrfAll": fm["chrfAll"],
                                "chrfFilled": fm["chrfFilled"],
                                "fastnatMean": fm["fastnatMean"],
                                "fastisoVerse": fm["fastisoVerse"],
                                "fastisoWin3": fm["fastisoWin3"],
                                "fastisoTermCons": fm["fastisoTermCons"],
                                "fastisoTermSplits": fm["fastisoTermSplits"],
                                "blank_rate": lm["blank_rate"],
                                "oov_blank_f1": lm["oov_blank_f1"],
                                "filled_token_precision": lm["filled_token_precision"],
                                "book_lex_entropy": lm["book_lex_entropy"],
                                "max_char4_jaccard_support": lm["max_char4_jaccard_support"],
                            }
                        )

            print(f"Evaluated {meta.iso} ({meta.family_name}) N_support={n_sup} done.", flush=True)

    eval_elapsed = time.time() - t0
    out_json = {
        "pooled_train_info": pooled_train_info,
        "contextual_train_info": ctx_train_info,
        "time_weights": time_weights,
        "eval_elapsed_sec": eval_elapsed,
        "records": all_records,
    }
    json_path = os.path.join(out_dir, "contextual_ablation_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)

    report_path = os.path.join(out_dir, "contextual_ablation_report.md")
    lines: List[str] = [
        "# Head-to-Head Ablation: Pooled Macro (`HierarchicalShuntDiffuser`) vs Contextual Cross-Attention (`ContextualShuntDiffuser`)",
        "",
        f"- **Pooled Baseline:** `HierarchicalShuntDiffuser` ({pooled_train_info['n_params']:,} params, best val loss `{pooled_train_info['best_val_loss']:.4f}`)",
        f"- **Contextual Model:** `ContextualShuntDiffuser` ({ctx_train_info['n_params']:,} params, best val loss `{ctx_train_info['best_val_loss']:.4f}`, device `{device}`)",
        f"- **Evaluation Runtime:** {eval_elapsed:.1f}s across 6 held-out Glottolog language families (`ceb`, `quc`, `hun`, `luo`, `arb`, `ena`)",
        "",
    ]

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
                    f"{100 * m['blank_rate']:.1f}% | {m['oov_blank_f1']:.3f} | {m['max_char4_jaccard_support']:.3f} |"
                )
            lines.append("")

    # Macro Gain Comparison (2B - 2A)
    lines.append("## Macro Shunt Gain Comparison (`2B - 2A` Across All 6 Families)")
    lines.append("")
    lines.append("| Setting | Arch | ΔchrF++ | ΔFastNat | ΔWin3 | ΔTermCons | ΔLexEnt↓ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for book in books:
        for n_sup in support_sizes:
            for arch_name, k2a, k2b in (
                ("Pooled Macro", "pooled_2A", "pooled_2B"),
                ("Contextual Cross-Attn", "ctx_2A", "ctx_2B"),
            ):
                s2a = _mean_metrics(
                    [r for r in all_records if r["book"] == book and r["n_support"] == n_sup and r["variant"] == k2a],
                    metric_cols,
                )
                s2b = _mean_metrics(
                    [r for r in all_records if r["book"] == book and r["n_support"] == n_sup and r["variant"] == k2b],
                    metric_cols,
                )
                lines.append(
                    f"| `{book}` N={n_sup} | {arch_name} | "
                    f"{s2b['chrfAll'] - s2a['chrfAll']:+.2f} | "
                    f"{s2b['fastnatMean'] - s2a['fastnatMean']:+.2f} | "
                    f"{s2b['fastisoWin3'] - s2a['fastisoWin3']:+.2f} | "
                    f"{s2b['fastisoTermCons'] - s2a['fastisoTermCons']:+.3f} | "
                    f"{s2b['book_lex_entropy'] - s2a['book_lex_entropy']:+.3f} |"
                )
    lines.append("")

    # Per-Language Breakdown 1JN N=1500
    lines.append("## Per-Language Breakdown — `1JN` (`N_support=1500`): Pooled 2B+Fast vs Contextual 2B+Fast")
    lines.append("")
    lines.append(
        "| ISO | Family | Pooled chrF++ | Ctx chrF++ | ΔchrF++ | Pooled Win3 | Ctx Win3 | Pooled TermCons | Ctx TermCons | Pooled LexEnt↓ | Ctx LexEnt↓ |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for meta in test_corpora:
        rp = next(
            r
            for r in all_records
            if r["iso"] == meta.iso and r["book"] == "1JN" and r["n_support"] == 1500 and r["variant"] == "pooled_2BF"
        )
        rc = next(
            r
            for r in all_records
            if r["iso"] == meta.iso and r["book"] == "1JN" and r["n_support"] == 1500 and r["variant"] == "ctx_2BF"
        )
        lines.append(
            f"| `{meta.iso}` | {meta.family_name} | {rp['chrfAll']:.2f} | {rc['chrfAll']:.2f} | "
            f"{rc['chrfAll'] - rp['chrfAll']:+.2f} | {rp['fastisoWin3']:.2f} | {rc['fastisoWin3']:.2f} | "
            f"{rp['fastisoTermCons']:.3f} | {rc['fastisoTermCons']:.3f} | "
            f"{rp['book_lex_entropy']:.3f} | {rc['book_lex_entropy']:.3f} |"
        )
    lines.append("")

    if time_weights:
        lines.append("## Learned Continuous Time-Routing Bias `B(t)` Schedule (Mean Across Layers & Heads)")
        lines.append("")
        lines.append("| Diffusion Step `t` | `w_disc` (Discourse Affinity) | `w_rel` (Same-Concept Match) | `w_conf` (Unmasked Confidence) | `w_reg` (Book Register Slots) |")
        lines.append("|---:|---:|---:|---:|---:|")
        for idx, tv in enumerate(time_weights["t"]):
            lines.append(
                f"| {tv:.1f} | {time_weights['w_disc'][idx]:+.3f} | {time_weights['w_rel'][idx]:+.3f} | "
                f"{time_weights['w_conf'][idx]:+.3f} | {time_weights['w_reg'][idx]:+.3f} |"
            )
        lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {json_path} and {report_path}", flush=True)


if __name__ == "__main__":
    main()
