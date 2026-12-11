#!/usr/bin/env python3
"""Iter 6 Benchmark: Tiny Symbolic Models + Bidirectional Shunting + WASM Ensembling.

Evaluates on the frozen 6-language zero-leakage ``english-nt-complete-v1`` PHM panel
(``spa``, ``aii``, ``nlx``, ``juy``, ``sus``, ``ttc``; ``n=25``/lang = 150 verses/arm):

1. Tiny math/code/reasoning/compact models (`0.6B–1.5B`) vs ``Qwen2.5-1.5B-Instruct``:
   - ``Qwen/Qwen2.5-1.5B-Instruct``
   - ``Qwen/Qwen2.5-Math-1.5B-Instruct``
   - ``Qwen/Qwen2.5-Coder-1.5B-Instruct``
   - ``deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B``
   - ``Qwen/Qwen3-0.6B``
2. Live **Bidirectional Passage <-> Verse Shunting** (`BiShunt_R2`) via ``FastIso`` +
   ``FastNat`` Rust->WASM diagnostics (selective re-decode + monotonic WASM gating).
3. **Multi-Candidate & Multi-Model Ensembling** (``E1_iso_mbr``, ``E2_iso_stitch``,
   ``E3_joint_iso_nat``, ``E4_passage_shunted``) over single-model and multi-model pools.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from constrained_translation.bidirectional_shunt import (
    bidirectional_shunt_book,
    ensemble_book_candidates,
)
from constrained_translation.example_selector import ExampleSelector
from constrained_translation.fast_macro_decoder import FastBatchedMacroDecoder
from constrained_translation.macro_speculator import MacroUnitIndex, _surface_words
from constrained_translation.prompt_builder import PromptBuilder
from constrained_translation.protocol import TranslationRequest
from constrained_translation.shunt_hybrid import (
    ShuntHybridPlanner,
    ShuntPrunedBase,
    build_shunt_pruned_macro_index,
    compute_script_bpe_fertility,
    compute_surface_epistemic_metrics,
    format_shunt_guided_prompt,
    select_adaptive_hybrid_mode,
)
from scripts.constrained_translation.run_hermes_benchmark import (
    DEFAULT_CORPUS_DIR,
    PANEL_LANGUAGES,
)
from scripts.constrained_translation.run_hybrid_fast_benchmark import (
    MODEL_PRESETS,
    _aggregate_across_langs,
    _bootstrap_arm_pair,
    _score_hypotheses,
    _strip_per_verse_from_summary,
)
from scripts.constrained_translation.run_iter4_unified_benchmark import (
    _aggregate_epistemic_summary,
    prepare_book_split,
)
from scripts.constrained_translation.run_ebible_factory_track1_low_resource_panel import (
    _decode_with_oom_fallback,
    _pick_safe_batch_size,
)
from shunt_diffusion.fast_bridge import FastBridgeSession

TINY_MODEL_SPECS: dict[str, str] = {
    "qwen2.5-1.5b": MODEL_PRESETS["qwen2.5-1.5b"],
    "qwen2.5-math-1.5b": "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "qwen2.5-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "deepseek-r1-1.5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
}


def _check_free_disk_gib(path: Path = Path("/home/clear")) -> float:
    target = path if path.exists() else Path("/")
    return shutil.disk_usage(target).free / (1024**3)


def main() -> None:
    parser = argparse.ArgumentParser(description="Iter 6 Symbolic + BiShunt + Ensemble Benchmark")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument(
        "--manifest-root",
        type=Path,
        default=Path("/home/clear/frontierrnd/slipstream-bench/runs/manifests"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("/home/clear/frontierrnd/slipstream-bench/runs/checkpoints/cumulative_iter3_sfl_ctx.pt"),
    )
    parser.add_argument(
        "--support-cache-dir",
        type=Path,
        default=Path("/home/clear/frontierrnd/slipstream-bench/runs/support_cache"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("/home/clear/frontierrnd/slipstream-bench/runs/ebible_factory_iter6/iter6_results.json"),
    )
    parser.add_argument(
        "--models",
        default="qwen2.5-1.5b,qwen2.5-math-1.5b,qwen2.5-coder-1.5b,deepseek-r1-1.5b,qwen3-0.6b",
    )
    parser.add_argument("--languages", default=",".join(PANEL_LANGUAGES.keys()))
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=140)
    parser.add_argument("--zipf-core", type=int, default=200)
    parser.add_argument("--min-disk-gib", type=float, default=18.0)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    langs = [x.strip() for x in args.languages.split(",") if x.strip()]
    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_root.mkdir(parents=True, exist_ok=True)

    # 1. Shared splits + Stack B plans + persistent FastBridge sessions per language
    planner = ShuntHybridPlanner(
        checkpoint_path=str(args.checkpoint) if args.checkpoint.exists() else None,
        device=args.device,
        tok_mode="sfl_skippheme",
        ablate_register=True,
        ablate_rel_bias=True,
        support_cache_dir=str(args.support_cache_dir),
    )
    prompt_builder = PromptBuilder()

    lang_shared: dict[str, dict[str, Any]] = {}
    b_pure_per_lang: dict[str, dict[str, Any]] = {}
    all_hyps_for_ensemble: dict[str, dict[str, list[str]]] = collections.defaultdict(dict)
    fast_sessions: dict[str, FastBridgeSession] = {}

    for l in langs:
        split = prepare_book_split(l, "PHM", args.corpus_dir, args.manifest_root, 25)
        items = split["items"]
        sup_src = Path(split["support_src_path"]).read_text(encoding="utf-8").splitlines()
        sup_tgt = Path(split["support_tgt_path"]).read_text(encoding="utf-8").splitlines()
        sup_vocab = {w for ln in sup_tgt for w in _surface_words(ln)}
        vrefs = [it["item_id"] for it in items]
        src_texts = [it["source_text"] for it in items]
        refs = [it["target_text"] for it in items]

        plan, sup_model = planner.plan_book(
            book="PHM",
            vrefs=vrefs,
            src_texts=src_texts,
            support_src=sup_src,
            support_tgt=sup_tgt,
        )

        selector = ExampleSelector(
            source_file=split["support_src_path"],
            target_file=split["support_tgt_path"],
            n_semantic=5,
            n_coverage=5,
        )
        base_prompts: list[str] = []
        guided_prompts: list[str] = []
        ep_prompts_by_mode: dict[str, list[str]] = {"H1": [], "H2": []}
        ex_targets_per_verse: list[list[str]] = []

        for idx_v, it in enumerate(items):
            examples = selector.select(it["source_text"], exclude_idx=None)
            req = TranslationRequest(
                item_id=it["item_id"],
                source_text=it["source_text"],
                semantic_examples=tuple(e for e in examples if e.selection_method == "semantic"),
                coverage_examples=tuple(e for e in examples if e.selection_method == "coverage"),
                attested_vocab=frozenset(sup_vocab),
                unk_spans=(),
                grammar_str="",
                prompt="",
            )
            bp = prompt_builder.build(req)
            base_prompts.append(bp)
            guided_prompts.append(format_shunt_guided_prompt(bp, plan, idx_v, include_draft_vocab=True))
            ep_prompts_by_mode["H1"].append(
                format_shunt_guided_prompt(bp, plan, idx_v, include_draft_vocab=False, include_epistemic_blanks=True)
            )
            ep_prompts_by_mode["H2"].append(
                format_shunt_guided_prompt(bp, plan, idx_v, include_draft_vocab=True, include_epistemic_blanks=True)
            )
            ex_targets_per_verse.append([e.target for e in examples])

        lang_shared[l] = {
            "vrefs": vrefs,
            "src_texts": src_texts,
            "refs": refs,
            "sup_src": sup_src,
            "sup_tgt": sup_tgt,
            "support_vocab": sup_vocab,
            "plan": plan,
            "support_model": sup_model,
            "base_prompts": base_prompts,
            "guided_prompts": guided_prompts,
            "ep_prompts_by_mode": ep_prompts_by_mode,
            "ex_targets_per_verse": ex_targets_per_verse,
        }

        fast_sessions[l] = FastBridgeSession(sup_src, sup_tgt)
        bm = _score_hypotheses(
            src_texts=src_texts,
            hyps=plan.shunt_clean_drafts,
            refs=refs,
            example_targets_per_verse=ex_targets_per_verse,
            support_targets=sup_tgt,
            support_vocab=sup_vocab,
            support_model=sup_model,
            wall_sec=plan.planning_ms / 1000.0,
        )
        ep_b = compute_surface_epistemic_metrics(
            src_texts, plan.shunt_annot_drafts, refs, sup_model, support_surface_vocab=sup_vocab
        )
        ep_b.pop("clean_hyp_texts", None)
        bm["epistemic"] = ep_b
        b_pure_per_lang[l] = bm
        all_hyps_for_ensemble[l]["B_pure"] = list(plan.shunt_clean_drafts)
        print(
            f"[B_pure][{l}] chrF++={bm['chrf_pp']:.2f} TermCons={bm['term_cons']:.3f} "
            f"OOV={bm['oov_word_pct']:.1f}% fit={plan.support_fit_ms:.0f}ms",
            flush=True,
        )

    # Free Stack B weights before loading HF LLMs on CUDA
    del planner
    gc.collect()
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()

    models_payload: dict[str, Any] = {}
    loaded_model_keys: list[str] = []
    ckpt_dir = args.out_json.parent / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    try:
        for m_key in model_keys:
            ckpt_path = ckpt_dir / f"{m_key}.json"
            if ckpt_path.exists():
                ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
                models_payload[m_key] = ck["payload"]
                loaded_model_keys.append(m_key)
                for l_c, arm_map in ck["hyps"].items():
                    for arm_c, hlist in arm_map.items():
                        all_hyps_for_ensemble[l_c][f"{m_key}|{arm_c}"] = hlist
                print(f"[Model][{m_key}] Loaded from checkpoint {ckpt_path}", flush=True)
                continue

            m_src = TINY_MODEL_SPECS.get(m_key, m_key)
            is_local = Path(m_src).exists()
            free_gib = _check_free_disk_gib()
            if not is_local and free_gib < args.min_disk_gib:
                print(
                    f"[SKIP][{m_key}] Free disk {free_gib:.1f} GiB < {args.min_disk_gib:.1f} GiB guard.",
                    flush=True,
                )
                continue

            print(f"\n[Model] Loading {m_key} ({m_src}) | disk_free={free_gib:.1f} GiB...", flush=True)
            bs_safe = _pick_safe_batch_size(args.device, args.batch_size)
            try:
                tokenizer = AutoTokenizer.from_pretrained(m_src, local_files_only=is_local)
                model = AutoModelForCausalLM.from_pretrained(
                    m_src, dtype=torch.bfloat16, local_files_only=is_local
                ).to(args.device)
                model.eval()
            except Exception as exc:
                print(f"[SKIP][{m_key}] Failed loading model: {exc}", flush=True)
                continue

            model_num_params = sum(p.numel() for p in model.parameters())
            print(f"[Model][{m_key}] {model_num_params/1e9:.2f}B params, micro_batch_size={bs_safe}", flush=True)
            extra_stop_ids: list[int] = []
            for tok_str in ("<|im_end|>", "<|endoftext|>"):
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    extra_stop_ids.append(tid)

            decoder = FastBatchedMacroDecoder(
                model,
                tokenizer,
                device=args.device,
                max_draft_len=12,
                max_new_tokens=args.max_tokens,
                beam_width=4,
                repeat_macro_penalty=1.0,
                compact_active_rows=True,
            )

            try:
                dummy_idx = MacroUnitIndex.build_language_base(
                    ["hola mundo."], tokenizer, max_words=50, use_sfl_skipgrams=False, extra_stop_ids=extra_stop_ids
                )
                _ = decoder.decode_batch(
                    ["English: Peace.\nTarget: Paz.\n[Translation]:"] * 2,
                    [dummy_idx] * 2,
                    mode="M0",
                    max_tokens=4,
                    batch_size=2,
                )
                decoder._compiled_cache.clear()
            except Exception as exc:
                print(f"[SKIP][{m_key}] Failed decoder warmup: {exc}", flush=True)
                del decoder, model, tokenizer
                gc.collect()
                if str(args.device).startswith("cuda"):
                    torch.cuda.empty_cache()
                continue

            loaded_model_keys.append(m_key)
            arms_per_lang: dict[str, dict[str, dict[str, Any]]] = {
                a: {} for a in ("A_M3a", "H1", "H2", "H3_adaptive_v5", "H3_epistemic", "BiShunt_R2")
            }
            adaptive_decisions: dict[str, dict[str, Any]] = {}
            bishunt_stats: dict[str, dict[str, Any]] = {}

            for l in langs:
                ls = lang_shared[l]
                sup_tgt = ls["sup_tgt"]
                plan = ls["plan"]
                ex_tgts_all = ls["ex_targets_per_verse"]
                vrefs = ls["vrefs"]

                fertility = compute_script_bpe_fertility(sup_tgt, tokenizer)
                chosen_mode = select_adaptive_hybrid_mode(fertility, model_num_params)
                adaptive_decisions[l] = {
                    "script_bpe_fertility": round(fertility, 3),
                    "chosen_mode": chosen_mode,
                }

                batch_ret_words = sorted(
                    {w for lst in ex_tgts_all for txt in lst for w in _surface_words(txt)}
                )
                base_6k = MacroUnitIndex.build_language_base(
                    sup_tgt,
                    tokenizer,
                    max_words=6000,
                    max_corpus_ngrams=1500,
                    min_corpus_ngram_freq=3,
                    use_sfl_skipgrams=True,
                    extra_stop_ids=extra_stop_ids,
                    extra_words=batch_ret_words,
                )
                indices_6k = [base_6k.with_retrieved_examples(ex_tgts_all[v], tokenizer) for v in range(len(vrefs))]
                pruned_base = ShuntPrunedBase.from_support(
                    sup_tgt,
                    tokenizer,
                    zipf_core_k=args.zipf_core,
                    base_index=base_6k,
                    extra_stop_ids=extra_stop_ids,
                )
                indices_pruned = [
                    build_shunt_pruned_macro_index(
                        plan=plan,
                        verse_idx=v,
                        pruned_base=pruned_base,
                        retrieved_target_texts=ex_tgts_all[v],
                        tokenizer=tokenizer,
                        allow_epistemic_blanks=False,
                    )
                    for v in range(len(vrefs))
                ]
                indices_epistemic = [
                    build_shunt_pruned_macro_index(
                        plan=plan,
                        verse_idx=v,
                        pruned_base=pruned_base,
                        retrieved_target_texts=ex_tgts_all[v],
                        tokenizer=tokenizer,
                        allow_epistemic_blanks=True,
                    )
                    for v in range(len(vrefs))
                ]

                for arm_name, a_prompts, a_indices in (
                    ("A_M3a", ls["base_prompts"], indices_6k),
                    ("H1", ls["base_prompts"], indices_pruned),
                    ("H2", ls["guided_prompts"], indices_pruned),
                    ("H3_epistemic", ls["ep_prompts_by_mode"][chosen_mode], indices_epistemic),
                ):
                    bres = _decode_with_oom_fallback(
                        decoder,
                        a_prompts,
                        a_indices,
                        mode="M3a",
                        max_tokens=args.max_tokens,
                        retrieved_examples_per_verse=ex_tgts_all,
                        batch_size=bs_safe,
                    )
                    raw_hyps = [r.text for r in bres.results]
                    hyps_scored = raw_hyps
                    ep_stat = None
                    if arm_name == "H3_epistemic":
                        ep_stat = compute_surface_epistemic_metrics(
                            ls["src_texts"],
                            raw_hyps,
                            ls["refs"],
                            ls["support_model"],
                            support_surface_vocab=ls["support_vocab"],
                        )
                        hyps_scored = ep_stat.pop("clean_hyp_texts")

                    m = _score_hypotheses(
                        src_texts=ls["src_texts"],
                        hyps=hyps_scored,
                        refs=ls["refs"],
                        example_targets_per_verse=ex_tgts_all,
                        support_targets=sup_tgt,
                        support_vocab=ls["support_vocab"],
                        support_model=ls["support_model"],
                        wall_sec=bres.wall_time_s,
                        output_tokens=[r.tokens_generated for r in bres.results],
                        verse_passes=[r.forward_passes for r in bres.results],
                        gpu_forward_calls=bres.gpu_forward_calls,
                        prefill_time_s=bres.prefill_time_s,
                    )
                    if ep_stat is not None:
                        m["epistemic"] = ep_stat
                    arms_per_lang[arm_name][l] = m
                    all_hyps_for_ensemble[l][f"{m_key}|{arm_name}"] = list(hyps_scored)
                    print(
                        f"[{m_key}][{arm_name}][{l}] chrF++={m['chrf_pp']:.2f} "
                        f"TermCons={m['term_cons']:.3f} OOV={m['oov_word_pct']:.1f}% "
                        f"dec={m['decode_tok_per_sec']:.0f} tok/s",
                        flush=True,
                    )

                # Derived H3_adaptive_v5
                v5_copy = dict(arms_per_lang[chosen_mode][l])
                v5_copy["chosen_mode"] = chosen_mode
                arms_per_lang["H3_adaptive_v5"][l] = v5_copy
                all_hyps_for_ensemble[l][f"{m_key}|H3_adaptive_v5"] = list(
                    all_hyps_for_ensemble[l][f"{m_key}|{chosen_mode}"]
                )

                # Live Bidirectional Passage <-> Verse Shunt (BiShunt_R2) over H3_adaptive_v5
                bires = bidirectional_shunt_book(
                    decoder=decoder,
                    plan=plan,
                    pruned_base=pruned_base,
                    base_prompts=ls["base_prompts"],
                    initial_drafts=all_hyps_for_ensemble[l][f"{m_key}|H3_adaptive_v5"],
                    sources=ls["src_texts"],
                    ex_targets_per_verse=ex_tgts_all,
                    fast_bridge=fast_sessions[l],
                    tokenizer=tokenizer,
                    support_vocab=ls["support_vocab"],
                    chosen_mode=chosen_mode,
                    max_tokens=args.max_tokens,
                    batch_size=bs_safe,
                )
                bi_m = _score_hypotheses(
                    src_texts=ls["src_texts"],
                    hyps=bires.final_drafts,
                    refs=ls["refs"],
                    example_targets_per_verse=ex_tgts_all,
                    support_targets=sup_tgt,
                    support_vocab=ls["support_vocab"],
                    support_model=ls["support_model"],
                    wall_sec=arms_per_lang["H3_adaptive_v5"][l]["wall_sec"] + bires.reshunt_wall_s,
                    output_tokens=[bires.reshunt_tokens],
                )
                arms_per_lang["BiShunt_R2"][l] = bi_m
                all_hyps_for_ensemble[l][f"{m_key}|BiShunt_R2"] = list(bires.final_drafts)
                bishunt_stats[l] = {
                    "flagged": len(bires.flagged_indices),
                    "accepted": len(bires.accepted_indices),
                    "r1_iso_verse": round(float(bires.round1_feedback.get("meanVerseIso", 0.0)), 3),
                    "r2_iso_verse": round(float(bires.round2_feedback.get("meanVerseIso", 0.0)), 3),
                    "r1_iso_win3": round(float(bires.round1_feedback.get("meanWin3Iso", 0.0)), 3),
                    "r2_iso_win3": round(float(bires.round2_feedback.get("meanWin3Iso", 0.0)), 3),
                    "r1_term_cons": round(float(bires.round1_feedback.get("termConsistencyRate", 0.0)), 3),
                    "r2_term_cons": round(float(bires.round2_feedback.get("termConsistencyRate", 0.0)), 3),
                    "reshunt_wall_s": round(bires.reshunt_wall_s, 3),
                    "chrf_delta": round(bi_m["chrf_pp"] - v5_copy["chrf_pp"], 3),
                }
                print(
                    f"[{m_key}][BiShunt_R2][{l}] flag={len(bires.flagged_indices)} "
                    f"acc={len(bires.accepted_indices)} chrF++={bi_m['chrf_pp']:.2f} "
                    f"({bishunt_stats[l]['chrf_delta']:+.2f}) TermCons={bi_m['term_cons']:.3f}",
                    flush=True,
                )

                decoder._compiled_cache.clear()
                gc.collect()
                if str(args.device).startswith("cuda"):
                    torch.cuda.empty_cache()

            summary_arms = {
                a: _aggregate_epistemic_summary(arms_per_lang[a], langs)
                for a in arms_per_lang
            }
            boot = {
                "H3_adaptive_v5_vs_A_M3a": _bootstrap_arm_pair(
                    arms_per_lang["H3_adaptive_v5"], arms_per_lang["A_M3a"], langs
                ),
                "BiShunt_R2_vs_H3_adaptive_v5": _bootstrap_arm_pair(
                    arms_per_lang["BiShunt_R2"], arms_per_lang["H3_adaptive_v5"], langs
                ),
                "BiShunt_R2_vs_A_M3a": _bootstrap_arm_pair(
                    arms_per_lang["BiShunt_R2"], arms_per_lang["A_M3a"], langs
                ),
            }
            models_payload[m_key] = {
                "model_src": m_src,
                "num_params": model_num_params,
                "adaptive_decisions": adaptive_decisions,
                "bishunt_stats": bishunt_stats,
                "summary": summary_arms,
                "paired_bootstrap": boot,
                "per_lang": {
                    a: {l: _strip_per_verse_from_summary(m) for l, m in arms_per_lang[a].items()}
                    for a in arms_per_lang
                },
            }
            model_hyps_ckpt = {
                l_c: {
                    a_c: all_hyps_for_ensemble[l_c][f"{m_key}|{a_c}"]
                    for a_c in ("A_M3a", "H1", "H2", "H3_adaptive_v5", "H3_epistemic", "BiShunt_R2")
                    if f"{m_key}|{a_c}" in all_hyps_for_ensemble[l_c]
                }
                for l_c in langs
            }
            ckpt_path.write_text(
                json.dumps({"payload": models_payload[m_key], "hyps": model_hyps_ckpt}, ensure_ascii=False),
                encoding="utf-8",
            )

            del decoder, model, tokenizer
            gc.collect()
            if str(args.device).startswith("cuda"):
                torch.cuda.empty_cache()

        # 2. Multi-Candidate & Multi-Model WASM Ensembling
        ensemble_pools: dict[str, list[str]] = {}
        if "qwen2.5-1.5b" in loaded_model_keys:
            ensemble_pools["Pool1_Single1.5B_Plus_B"] = [
                "B_pure",
                "qwen2.5-1.5b|H1",
                "qwen2.5-1.5b|H2",
                "qwen2.5-1.5b|BiShunt_R2",
            ]
        if len(loaded_model_keys) >= 2:
            ensemble_pools["Pool2_MultiModel_V5_Plus_B"] = ["B_pure"] + [
                f"{mk}|H3_adaptive_v5" for mk in loaded_model_keys
            ]
            ensemble_pools["Pool3_Rich_All_BiShunt"] = ["B_pure"] + [
                f"{mk}|{arm}"
                for mk in loaded_model_keys
                for arm in ("H1", "H2", "BiShunt_R2")
            ]
            clean_diverse = [
                mk
                for mk in ("qwen2.5-1.5b", "qwen2.5-coder-1.5b", "deepseek-r1-1.5b", "qwen3-0.6b")
                if mk in loaded_model_keys
            ]
            if len(clean_diverse) >= 2:
                ensemble_pools["Pool4_Clean_Diverse_Plus_B"] = ["B_pure"] + [
                    f"{mk}|{arm}"
                    for mk in clean_diverse
                    for arm in ("H1", "H2", "BiShunt_R2")
                ]

        ensembles_payload: dict[str, Any] = {}
        for pool_name, member_keys in ensemble_pools.items():
            ens_arms_per_lang: dict[str, dict[str, dict[str, Any]]] = {
                k: {} for k in ("E1_iso_mbr", "E2_iso_stitch", "E3_joint_iso_nat", "E4_passage_shunted")
            }
            ens_hist: dict[str, dict[str, int]] = {}
            for l in langs:
                ls = lang_shared[l]
                cand_map = {
                    mk: all_hyps_for_ensemble[l][mk]
                    for mk in member_keys
                    if mk in all_hyps_for_ensemble[l]
                }
                eres = ensemble_book_candidates(
                    sources=ls["src_texts"],
                    candidate_books_by_name=cand_map,
                    fast_bridge=fast_sessions[l],
                    support_model=ls["support_model"],
                )
                ens_hist[l] = eres.source_arm_histogram
                for e_name, hyps in eres.books.items():
                    ens_arms_per_lang[e_name][l] = _score_hypotheses(
                        src_texts=ls["src_texts"],
                        hyps=hyps,
                        refs=ls["refs"],
                        example_targets_per_verse=ls["ex_targets_per_verse"],
                        support_targets=ls["sup_tgt"],
                        support_vocab=ls["support_vocab"],
                        support_model=ls["support_model"],
                        wall_sec=eres.passage_wall_s,
                    )

            ens_summary = {e: _aggregate_across_langs(ens_arms_per_lang[e], langs) for e in ens_arms_per_lang}
            ens_boot: dict[str, Any] = {}
            if "qwen2.5-1.5b" in models_payload:
                from metrics.chrf import chrF_plus_plus as _chrf

                base_15_pv = {
                    l: {
                        "chrf_per_verse": [
                            100.0 * _chrf(h, r)
                            for h, r in zip(
                                all_hyps_for_ensemble[l]["qwen2.5-1.5b|H3_adaptive_v5"],
                                lang_shared[l]["refs"],
                            )
                        ]
                    }
                    for l in langs
                }
                for e in ens_arms_per_lang:
                    ens_boot[f"{e}_vs_qwen2.5-1.5b_v5"] = _bootstrap_arm_pair(
                        ens_arms_per_lang[e], base_15_pv, langs
                    )
            for e in ens_arms_per_lang:
                ens_boot[f"{e}_vs_B_pure"] = _bootstrap_arm_pair(
                    ens_arms_per_lang[e], b_pure_per_lang, langs
                )

            ensembles_payload[pool_name] = {
                "members": member_keys,
                "summary": ens_summary,
                "paired_bootstrap": ens_boot,
                "source_arm_histogram": ens_hist,
                "per_lang": {
                    e: {l: _strip_per_verse_from_summary(m) for l, m in ens_arms_per_lang[e].items()}
                    for e in ens_arms_per_lang
                },
            }
            print(
                f"\n[Ensemble][{pool_name}] E1={ens_summary['E1_iso_mbr']['chrf_pp']:.2f} "
                f"E2_stitch={ens_summary['E2_iso_stitch']['chrf_pp']:.2f} "
                f"E3_joint={ens_summary['E3_joint_iso_nat']['chrf_pp']:.2f} "
                f"E4_shunt={ens_summary['E4_passage_shunted']['chrf_pp']:.2f} "
                f"(TermCons {ens_summary['E4_passage_shunted']['term_cons']:.3f})",
                flush=True,
            )

    finally:
        for sess in fast_sessions.values():
            sess.close()

    # Model vs qwen2.5-1.5b cross-model bootstrap comparisons
    cross_boot: dict[str, Any] = {}
    if "qwen2.5-1.5b" in loaded_model_keys:
        from metrics.chrf import chrF_plus_plus as _chrf

        base_v5_pv = {
            l: {
                "chrf_per_verse": [
                    100.0 * _chrf(h, r)
                    for h, r in zip(
                        all_hyps_for_ensemble[l]["qwen2.5-1.5b|H3_adaptive_v5"],
                        lang_shared[l]["refs"],
                    )
                ]
            }
            for l in langs
        }
        for mk in loaded_model_keys:
            if mk == "qwen2.5-1.5b":
                continue
            cand_pv = {
                l: {
                    "chrf_per_verse": [
                        100.0 * _chrf(h, r)
                        for h, r in zip(
                            all_hyps_for_ensemble[l][f"{mk}|H3_adaptive_v5"],
                            lang_shared[l]["refs"],
                        )
                    ]
                }
                for l in langs
            }
            cross_boot[f"{mk}_v5_vs_qwen2.5-1.5b_v5"] = _bootstrap_arm_pair(cand_pv, base_v5_pv, langs)

    out_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "book": "PHM",
        "languages": langs,
        "loaded_models": loaded_model_keys,
        "B_pure": {
            "summary": _aggregate_epistemic_summary(b_pure_per_lang, langs),
            "per_lang": {l: _strip_per_verse_from_summary(m) for l, m in b_pure_per_lang.items()},
        },
        "models": models_payload,
        "cross_model_bootstrap": cross_boot,
        "ensembles": ensembles_payload,
    }
    args.out_json.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Iter 6 results: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
