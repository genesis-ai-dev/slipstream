"""Cumulative Iteration 3: Calibrated SFL Skip-Pheme Tokenizer + Native ContextualShuntDiffuser + Component Weight Check."""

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
from shunt_diffusion.stage2_infer import (
    decode_neural_micro_only,
    decode_neural_shunt,
    load_stage2_model,
)
from shunt_diffusion.stage2_train import get_device, train_stage2_model

CUMULATIVE_ORDER = [
    ("iter1_pooled_t0", "Iter 1: Whole-Word (T0) + Pooled Macro"),
    ("iter2_ctx_t0", "Iter 2: Whole-Word (T0) + Contextual Cross-Attn"),
    ("iter3_zeroshot_t2", "Iter 3a: Calibrated SFL (T2) + T0 Ctx (Zero-Shot)"),
    ("iter3_full", "Iter 3b: Calibrated SFL (T2) + Native Ctx (Full)"),
]

ABLATION_ORDER = [
    ("iter3_full", "Full Stack (Calibrated T2 + Native Ctx + Fast)"),
    ("no_fast_bridge", "- FastIso/FastNat Bridge"),
    ("no_remask_critic", "- Iterative Remasking & Fast Bridge"),
    ("no_rel_bias", "- Same-Concept Bias (w_rel=0)"),
    ("no_register_slots", "- 4 Book Register Slots"),
    ("no_neighbor_slots", "- Top-4 Neighbor Verse Slots"),
    ("no_macro_2A", "- All Macro Cross-Attn (2A Micro-Only)"),
]


def _mean_metrics(rows: List[Dict[str, Any]], keys: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and np.isfinite(r[k])]
        out[k] = float(np.mean(vals)) if vals else 0.0
    return out


def _ckpt_meta(ckpt_path: str, device: torch.device, default_arch: str) -> Dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hist = ckpt.get("history") or []
    best_val = min((float(h["val_loss"]) for h in hist), default=0.0)
    return {
        "arch": ckpt.get("arch", default_arch),
        "tok_mode": ckpt.get("tok_mode", "whole_word"),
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

    t0_cache = os.path.join(out_dir, "cache", "train_episodes.pkl")
    t2_cache = os.path.join(out_dir, "cache", "train_episodes_sfl_v2.pkl")

    iter1_ckpt = os.path.join(out_dir, "checkpoints", "pooled_shunt_diffuser_f8.pt")
    iter2_ckpt = os.path.join(out_dir, "checkpoints", "contextual_shunt_diffuser.pt")
    iter3_ckpt = os.path.join(out_dir, "checkpoints", "cumulative_iter3_sfl_ctx.pt")

    device = get_device()
    if not os.path.exists(iter1_ckpt):
        iter1_meta = train_stage2_model(
            checkpoint_path=iter1_ckpt,
            cache_path=t0_cache,
            epochs=args.epochs,
            lr=1e-3,
            seed=42,
            arch="pooled",
        )
    else:
        iter1_meta = _ckpt_meta(iter1_ckpt, device, "pooled")

    if not os.path.exists(iter2_ckpt):
        iter2_meta = train_stage2_model(
            checkpoint_path=iter2_ckpt,
            cache_path=t0_cache,
            epochs=args.epochs,
            lr=1e-3,
            seed=42,
            arch="contextual",
        )
    else:
        iter2_meta = _ckpt_meta(iter2_ckpt, device, "contextual")

    if args.retrain or not os.path.exists(iter3_ckpt):
        iter3_meta = train_stage2_model(
            checkpoint_path=iter3_ckpt,
            cache_path=t2_cache,
            epochs=args.epochs,
            lr=1e-3,
            seed=42,
            arch="contextual",
            tok_mode="sfl_skippheme",
            max_slots=52,
        )
    else:
        iter3_meta = _ckpt_meta(iter3_ckpt, device, "contextual")

    pooled_t0_model = load_stage2_model(iter1_ckpt, device=device)
    ctx_t0_model = load_stage2_model(iter2_ckpt, device=device)
    ctx_t2_model = load_stage2_model(iter3_ckpt, device=device)

    time_weights = (
        ctx_t2_model.inspect_time_weights((1.0, 0.7, 0.4, 0.1))
        if hasattr(ctx_t2_model, "inspect_time_weights")
        else {}
    )

    vref_idx = load_vref_index()
    src_lines = load_corpus_lines(SOURCE_FILE)
    _, test_corpora = build_train_test_split(vref_idx)

    eval_specs = [("1JN", 1500), ("1JN", 250), ("PHM", 1500)]
    intrinsic_rows: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = []
    samples_1jn_1500: List[Dict[str, Any]] = []

    t0 = time.time()
    for meta in test_corpora:
        tgt_lines = load_corpus_lines(meta.path)
        by_nsup: Dict[int, Dict[str, Any]] = {}
        for n_sup in (1500, 250):
            _, s_sup, t_sup = sample_support_pairs(
                vref_idx, src_lines, tgt_lines, n_support=n_sup, seed=42
            )
            sup_t0 = SupportModel(s_sup, t_sup, em_iters=5, top_k_ibm=24)
            s_tok_t2 = SFLTokenizer.fit(s_sup, mode="sfl_skippheme")
            t_tok_t2 = SFLTokenizer.fit(t_sup, mode="sfl_skippheme")
            sup_t2 = SupportModel(
                s_sup,
                t_sup,
                em_iters=5,
                top_k_ibm=24,
                src_tokenizer=s_tok_t2,
                tgt_tokenizer=t_tok_t2,
            )
            by_nsup[n_sup] = {
                "s_sup": s_sup,
                "t_sup": t_sup,
                "sup_t0": sup_t0,
                "sup_t2": sup_t2,
                "t_tok_t0": SFLTokenizer(mode="whole_word"),
                "t_tok_t2": t_tok_t2,
            }

        for book, n_sup in eval_specs:
            pack = by_nsup[n_sup]
            s_sup = pack["s_sup"]
            t_sup = pack["t_sup"]
            sup_t0: SupportModel = pack["sup_t0"]
            sup_t2: SupportModel = pack["sup_t2"]
            t_tok_t0: SFLTokenizer = pack["t_tok_t0"]
            t_tok_t2: SFLTokenizer = pack["t_tok_t2"]

            vr, s_bk, t_bk = extract_book_verses(vref_idx, src_lines, tgt_lines, book)

            # Intrinsic tokenizer health on 1JN
            if book == "1JN":
                for tok_key, tok_lbl, sup_obj, t_tok_obj, max_s in (
                    ("T0", "T0: Whole-Word", sup_t0, t_tok_t0, 40),
                    ("T2", "T2: Calibrated SFL Skip-Pheme", sup_t2, t_tok_t2, 52),
                ):
                    ep_gold = build_book_episode(
                        sup_obj,
                        book,
                        vr,
                        s_bk,
                        t_bk,
                        use_gold_lengths=True,
                        max_slots=max_s,
                    )
                    assert ep_gold.gold_labels is not None and ep_gold.is_true_oov is not None
                    valid = ep_gold.gold_labels >= 0
                    cov = float((ep_gold.gold_labels[valid] < BLANK_IDX).mean())
                    oov = float(ep_gold.is_true_oov[valid].mean())
                    avg_len = float(np.mean([len(t_tok_obj.encode(line)) for line in t_bk]))
                    exact_rt = sum(
                        1
                        for line in t_bk
                        if t_tok_obj.detokenize(t_tok_obj.encode(line))
                        == " ".join(t_tok_t0.encode(line))
                    ) / max(1, len(t_bk))
                    intrinsic_rows.append(
                        {
                            "iso": meta.iso,
                            "family": meta.family_name,
                            "n_support": n_sup,
                            "tok_key": tok_key,
                            "tok_label": tok_lbl,
                            "oov_rate": oov,
                            "pool_coverage": cov,
                            "avg_len": avg_len,
                            "roundtrip_exact": exact_rt,
                        }
                    )

            ep_t0 = build_book_episode(sup_t0, book, vr, s_bk, t_bk, use_gold_lengths=False, max_slots=40)
            ep_t2 = build_book_episode(sup_t2, book, vr, s_bk, t_bk, use_gold_lengths=False, max_slots=52)

            with FastBridgeSession(s_sup, t_sup) as fb:
                decoded: Dict[str, Any] = {
                    "iter1_pooled_t0": (
                        ep_t0,
                        sup_t0,
                        decode_neural_shunt(pooled_t0_model, sup_t0, ep_t0, device=device, fast_bridge=fb),
                    ),
                    "iter2_ctx_t0": (
                        ep_t0,
                        sup_t0,
                        decode_neural_shunt(ctx_t0_model, sup_t0, ep_t0, device=device, fast_bridge=fb),
                    ),
                    "iter3_zeroshot_t2": (
                        ep_t2,
                        sup_t2,
                        decode_neural_shunt(ctx_t0_model, sup_t2, ep_t2, device=device, fast_bridge=fb),
                    ),
                    "iter3_full": (
                        ep_t2,
                        sup_t2,
                        decode_neural_shunt(ctx_t2_model, sup_t2, ep_t2, device=device, fast_bridge=fb),
                    ),
                }

                # Leave-one-out component sanity checks on 1JN
                if book == "1JN":
                    decoded["no_fast_bridge"] = (
                        ep_t2,
                        sup_t2,
                        decode_neural_shunt(ctx_t2_model, sup_t2, ep_t2, device=device, fast_bridge=None),
                    )
                    decoded["no_remask_critic"] = (
                        ep_t2,
                        sup_t2,
                        decode_neural_shunt(
                            ctx_t2_model,
                            sup_t2,
                            ep_t2,
                            device=device,
                            fast_bridge=None,
                            disable_remask=True,
                        ),
                    )
                    decoded["no_rel_bias"] = (
                        ep_t2,
                        sup_t2,
                        decode_neural_shunt(
                            ctx_t2_model,
                            sup_t2,
                            ep_t2,
                            device=device,
                            fast_bridge=fb,
                            ablate_rel_bias=True,
                        ),
                    )
                    decoded["no_register_slots"] = (
                        ep_t2,
                        sup_t2,
                        decode_neural_shunt(
                            ctx_t2_model,
                            sup_t2,
                            ep_t2,
                            device=device,
                            fast_bridge=fb,
                            ablate_register=True,
                        ),
                    )
                    decoded["no_neighbor_slots"] = (
                        ep_t2,
                        sup_t2,
                        decode_neural_shunt(
                            ctx_t2_model,
                            sup_t2,
                            ep_t2,
                            device=device,
                            fast_bridge=fb,
                            ablate_neighbors=True,
                        ),
                    )
                    decoded["no_macro_2A"] = (
                        ep_t2,
                        sup_t2,
                        decode_neural_micro_only(ctx_t2_model, sup_t2, ep_t2, device=device),
                    )

                local_map: Dict[str, Any] = {}
                eval_payload: List[Dict[str, Any]] = []
                for v_key, (ep_v, sup_v, res_v) in decoded.items():
                    lm = compute_local_metrics(ep_v, sup_v, res_v.state, t_sup)
                    local_map[v_key] = lm
                    eval_payload.append(
                        {
                            "name": v_key,
                            "sources": s_bk,
                            "clean_drafts": lm["clean_drafts"],
                            "references": t_bk,
                        }
                    )

                fast_map = {x["name"]: x for x in fb.eval_drafts(eval_payload)}
                for v_key in decoded:
                    lm = local_map[v_key]
                    fm = fast_map[v_key]
                    all_records.append(
                        {
                            "iso": meta.iso,
                            "family": meta.family_name,
                            "book": book,
                            "n_support": n_sup,
                            "variant": v_key,
                            "chrfAll": fm["chrfAll"],
                            "chrfFilled": fm["chrfFilled"],
                            "fastnatMean": fm["fastnatMean"],
                            "fastisoWin3": fm["fastisoWin3"],
                            "fastisoTermCons": fm["fastisoTermCons"],
                            "book_lex_entropy": lm["book_lex_entropy"],
                            "filled_token_precision": lm["filled_token_precision"],
                            "blank_rate": lm["blank_rate"],
                            "oov_blank_f1": lm["oov_blank_f1"],
                            "max_char4_jaccard_support": lm["max_char4_jaccard_support"],
                        }
                    )

                if book == "1JN" and n_sup == 1500 and meta.iso in ("ceb", "hun", "arb", "quc"):
                    idx_s = min(4, len(vr) - 1)
                    samples_1jn_1500.append(
                        {
                            "iso": meta.iso,
                            "family": meta.family_name,
                            "vref": vr[idx_s],
                            "source": s_bk[idx_s],
                            "gold": t_bk[idx_s],
                            "iter2_ctx_t0": local_map["iter2_ctx_t0"]["annot_drafts"][idx_s],
                            "iter3_full": local_map["iter3_full"]["annot_drafts"][idx_s],
                        }
                    )

        print(f"Evaluated {meta.iso} ({meta.family_name}) done.", flush=True)

    eval_elapsed = time.time() - t0
    out_json = {
        "iter1_meta": iter1_meta,
        "iter2_meta": iter2_meta,
        "iter3_meta": iter3_meta,
        "time_weights": time_weights,
        "eval_elapsed_sec": eval_elapsed,
        "intrinsic_rows": intrinsic_rows,
        "records": all_records,
        "samples_1jn_1500": samples_1jn_1500,
    }
    json_path = os.path.join(out_dir, "cumulative_iter3_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)

    metric_cols = [
        "chrfAll",
        "fastnatMean",
        "fastisoWin3",
        "fastisoTermCons",
        "book_lex_entropy",
        "filled_token_precision",
        "blank_rate",
        "oov_blank_f1",
    ]
    report_path = os.path.join(out_dir, "cumulative_iter3_report.md")
    lines: List[str] = [
        "# Cumulative Iteration 3 Report: Calibrated SFL Skip-Pheme + Native Contextual Cross-Attention",
        "",
        f"- **Iter 1 (T0 + Pooled Macro):** `HierarchicalShuntDiffuser` ({iter1_meta['n_params']:,} params, best val loss `{iter1_meta['best_val_loss']:.4f}`)",
        f"- **Iter 2 (T0 + Contextual Cross-Attn):** `ContextualShuntDiffuser` ({iter2_meta['n_params']:,} params, best val loss `{iter2_meta['best_val_loss']:.4f}`)",
        f"- **Iter 3 (Calibrated T2 SFL Skip-Pheme + Native Ctx):** `ContextualShuntDiffuser` ({iter3_meta['n_params']:,} params, `max_slots=52`, best val loss `{iter3_meta['best_val_loss']:.4f}`, device `{device}`)",
        f"- **Evaluation Runtime:** {eval_elapsed:.1f}s across 6 unseen Glottolog families (`ceb`, `quc`, `hun`, `luo`, `arb`, `ena`)",
        "",
        "## 1. Intrinsic Tokenizer Health (`1JN`, 6 Unseen Families)",
        "",
        "| Support | Tokenizer | OOV Rate↓ | Pool Cov (C=48)↑ | Avg Len | RoundTrip |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for n_sup in (1500, 250):
        for tok_key, tok_lbl in (("T0", "T0: Whole-Word"), ("T2", "T2: Calibrated SFL Skip-Pheme")):
            sub = [r for r in intrinsic_rows if r["n_support"] == n_sup and r["tok_key"] == tok_key]
            m = _mean_metrics(sub, ["oov_rate", "pool_coverage", "avg_len", "roundtrip_exact"])
            lines.append(
                f"| {n_sup} | {tok_lbl} | {100 * m['oov_rate']:.2f}% | {100 * m['pool_coverage']:.1f}% | "
                f"{m['avg_len']:.1f} | {100 * m['roundtrip_exact']:.1f}% |"
            )
    lines.append("")

    for book, n_sup in eval_specs:
        lines.append(f"## 2. Cumulative Progression (`{book}`, `N_support={n_sup}`)")
        lines.append("")
        lines.append("| Stage | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for v_key, v_label in CUMULATIVE_ORDER:
            sub = [
                r
                for r in all_records
                if r["book"] == book and r["n_support"] == n_sup and r["variant"] == v_key
            ]
            m = _mean_metrics(sub, metric_cols)
            lines.append(
                f"| {v_label} | {m['chrfAll']:.2f} | {m['fastnatMean']:.2f} | {m['fastisoWin3']:.2f} | "
                f"{m['fastisoTermCons']:.3f} | {m['book_lex_entropy']:.3f} | {m['filled_token_precision']:.3f} | "
                f"{100 * m['blank_rate']:.1f}% | {m['oov_blank_f1']:.3f} |"
            )
        lines.append("")

    lines.append("## 3. Per-Language Breakdown (`1JN`, `N_support=1500`): Iter 2 (`T0+Ctx`) vs Iter 3 (`Calibrated T2+Native Ctx`)")
    lines.append("")
    lines.append("| ISO | Family | Iter 2 chrF++ | Iter 3 chrF++ | ΔchrF++ | Iter 2 Win3 | Iter 3 Win3 | Iter 2 TermCons | Iter 3 TermCons | Iter 2 Blank% | Iter 3 Blank% |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for meta in test_corpora:
        r2 = next(
            r for r in all_records if r["iso"] == meta.iso and r["book"] == "1JN" and r["n_support"] == 1500 and r["variant"] == "iter2_ctx_t0"
        )
        r3 = next(
            r for r in all_records if r["iso"] == meta.iso and r["book"] == "1JN" and r["n_support"] == 1500 and r["variant"] == "iter3_full"
        )
        lines.append(
            f"| `{meta.iso}` | {meta.family_name} | {r2['chrfAll']:.2f} | {r3['chrfAll']:.2f} | "
            f"{r3['chrfAll'] - r2['chrfAll']:+.2f} | {r2['fastisoWin3']:.2f} | {r3['fastisoWin3']:.2f} | "
            f"{r2['fastisoTermCons']:.3f} | {r3['fastisoTermCons']:.3f} | {100*r2['blank_rate']:.1f}% | {100*r3['blank_rate']:.1f}% |"
        )
    lines.append("")

    for n_sup in (1500, 250):
        lines.append(f"## 4. Component Weight Sanity-Check (`1JN`, `N_support={n_sup}`, Leave-One-Out on Iter 3)")
        lines.append("")
        lines.append("| Ablation | chrF++ | ΔchrF++ | FastNat | FastIso Win3 | TermCons | OOV Blank F1 | Blank% |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        base_m = _mean_metrics(
            [r for r in all_records if r["book"] == "1JN" and r["n_support"] == n_sup and r["variant"] == "iter3_full"],
            metric_cols,
        )
        for v_key, v_label in ABLATION_ORDER:
            sub = [
                r
                for r in all_records
                if r["book"] == "1JN" and r["n_support"] == n_sup and r["variant"] == v_key
            ]
            m = _mean_metrics(sub, metric_cols)
            delta = m["chrfAll"] - base_m["chrfAll"] if v_key != "iter3_full" else 0.0
            delta_str = "—" if v_key == "iter3_full" else f"{delta:+.2f}"
            lines.append(
                f"| {v_label} | {m['chrfAll']:.2f} | {delta_str} | {m['fastnatMean']:.2f} | {m['fastisoWin3']:.2f} | "
                f"{m['fastisoTermCons']:.3f} | {m['oov_blank_f1']:.3f} | {100 * m['blank_rate']:.1f}% |"
            )
        lines.append("")

    if time_weights:
        lines.append("## 5. Learned Time-Routing Bias `B(t)` Schedule (Iter 3 Native SFL Model)")
        lines.append("")
        lines.append("| Step `t` | `w_disc` | `w_rel` | `w_conf` | `w_reg` |")
        lines.append("|---:|---:|---:|---:|---:|")
        for i, tv in enumerate(time_weights["t"]):
            lines.append(
                f"| {tv:.1f} | {time_weights['w_disc'][i]:+.3f} | {time_weights['w_rel'][i]:+.3f} | "
                f"{time_weights['w_conf'][i]:+.3f} | {time_weights['w_reg'][i]:+.3f} |"
            )
        lines.append("")

    if samples_1jn_1500:
        lines.append("## 6. Qualitative `1JN 1:5` Samples (`Iter 2 T0+Ctx` vs `Iter 3 Calibrated T2+Native Ctx`)")
        lines.append("")
        for sv in samples_1jn_1500:
            lines.append(f"### `{sv['iso']}` ({sv['family']}) — {sv['vref']}")
            lines.append(f"- **Source (BSB):** {sv['source']}")
            lines.append(f"- **Gold:** {sv['gold']}")
            lines.append(f"- **Iter 2 (`T0+Ctx`):** {sv['iter2_ctx_t0']}")
            lines.append(f"- **Iter 3 (`Calibrated T2+Native Ctx`):** {sv['iter3_full']}")
            lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {json_path} and {report_path}", flush=True)


if __name__ == "__main__":
    main()
