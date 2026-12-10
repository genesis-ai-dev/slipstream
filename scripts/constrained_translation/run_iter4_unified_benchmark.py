#!/usr/bin/env python3
"""Iter 4 Unified Stack B x Stack A Benchmark Runner (PHM + Multi-Chapter 1JN).

Benchmarks:
  - Vectorized IBM1 EM + cached SupportModel + Stack B Iter 3 optimal config
    (``ablate_register=True``, ``ablate_rel_bias=True``)
  - Active-row KV compaction in ``FastBatchedMacroDecoder``
  - Glossary-only ``H2_lite``, zero-leakage ``H3_adaptive`` router, and
    calibrated ``[___:concept]`` epistemic abstention ``H3_epistemic``
across both ``PHM`` (6 langs x 25 = 150 verses) and multi-chapter ``1JN``
(6 langs x 105 = 630 verses).
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from constrained_translation.example_selector import ExampleSelector
from constrained_translation.experiment.manifest import _passes_filters
from constrained_translation.fast_macro_decoder import (
    BatchedMacroDecodeResult,
    FastBatchedMacroDecoder,
)
from constrained_translation.macro_speculator import (
    MacroUnitIndex,
    _surface_words,
    char_4gram_jaccard,
)
from constrained_translation.prompt_builder import PromptBuilder
from constrained_translation.protocol import TranslationRequest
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
from constrained_translation.text_normalize import normalize_source_units
from metrics.chrf import chrF_plus_plus
from scripts.constrained_translation.run_hermes_benchmark import (
    DEFAULT_CORPUS_DIR,
    HELD_OUT_BOOKS,
    NT_BOOKS_SET,
    PANEL_LANGUAGES,
    _corpus_bleu,
    _paired_bootstrap_ci,
    _word_levenshtein,
    prepare_language_split,
)
from scripts.constrained_translation.run_hybrid_fast_benchmark import (
    MODEL_PRESETS,
    _aggregate_across_langs,
    _bootstrap_arm_pair,
    _score_hypotheses,
    _strip_per_verse_from_summary,
)


DEFAULT_PHM_ARMS = [
    "B_pure",
    "A_M1",
    "A_M3a",
    "H1",
    "H2_lite",
    "H2",
    "H3_adaptive",
    "H3_epistemic",
]
DEFAULT_1JN_ARMS = ["B_pure", "A_M3a", "H3_adaptive", "H3_epistemic"]


def prepare_book_split(
    lang: str,
    book: str,
    corpus_dir: Path,
    manifest_root: Path,
    n_phm_default: int = 25,
) -> dict[str, Any]:
    """Load/prepare strictly zero-leakage book-disjoint split for ``PHM`` or ``1JN``."""
    if book == "PHM":
        return prepare_language_split(lang, corpus_dir, manifest_root, n_phm_default)

    meta = PANEL_LANGUAGES[lang]
    lang_dir = manifest_root / lang
    lang_dir.mkdir(parents=True, exist_ok=True)
    tag = book.lower()
    heldout_path = lang_dir / f"heldout_{tag}.jsonl"
    sup_src_path = lang_dir / f"support_src_{tag}.txt"
    sup_tgt_path = lang_dir / f"support_tgt_{tag}.txt"
    meta_path = lang_dir / f"split_meta_{tag}.json"

    if (
        heldout_path.exists()
        and sup_src_path.exists()
        and sup_tgt_path.exists()
        and meta_path.exists()
    ):
        items = [
            json.loads(ln)
            for ln in heldout_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if items:
            return {
                "lang": lang,
                "items": items,
                "support_src_path": str(sup_src_path),
                "support_tgt_path": str(sup_tgt_path),
                "meta": json.loads(meta_path.read_text(encoding="utf-8")),
            }

    eng_lines = (corpus_dir / "eng-engULB.txt").read_text(encoding="utf-8").splitlines()
    tgt_lines = (corpus_dir / meta["target_file"]).read_text(encoding="utf-8").splitlines()
    vrefs = [v.strip() for v in (corpus_dir / "vref.txt").read_text(encoding="utf-8").splitlines()]
    n_rows = min(len(eng_lines), len(tgt_lines), len(vrefs))

    book_rows: list[int] = []
    other_nt_rows: list[int] = []
    for i in range(n_rows):
        vref = vrefs[i]
        bk = vref.split()[0] if vref else ""
        if bk not in NT_BOOKS_SET:
            continue
        ok, _ = _passes_filters(eng_lines[i], tgt_lines[i])
        if not ok:
            continue
        if bk == book:
            book_rows.append(i)
        elif bk not in HELD_OUT_BOOKS:
            other_nt_rows.append(i)

    heldout_src_seqs = {tuple(normalize_source_units(eng_lines[idx])) for idx in book_rows}
    items = [
        {
            "item_id": vrefs[idx],
            "corpus_idx": idx,
            "source_text": eng_lines[idx].strip(),
            "target_text": tgt_lines[idx].strip(),
        }
        for idx in book_rows
    ]

    sup_src_lines: list[str] = []
    sup_tgt_lines: list[str] = []
    excluded_equiv = 0
    for idx in other_nt_rows:
        if tuple(normalize_source_units(eng_lines[idx])) in heldout_src_seqs:
            excluded_equiv += 1
            continue
        sup_src_lines.append(eng_lines[idx].strip())
        sup_tgt_lines.append(tgt_lines[idx].strip())

    heldout_path.write_text(
        "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n",
        encoding="utf-8",
    )
    sup_src_path.write_text("\n".join(sup_src_lines) + "\n", encoding="utf-8")
    sup_tgt_path.write_text("\n".join(sup_tgt_lines) + "\n", encoding="utf-8")
    split_meta = {
        "lang": lang,
        "book": book,
        "n_heldout": len(items),
        "n_support_nt": len(sup_src_lines),
        "excluded_source_equiv": excluded_equiv,
        "heldout_books": list(HELD_OUT_BOOKS),
    }
    meta_path.write_text(json.dumps(split_meta, indent=2), encoding="utf-8")
    return {
        "lang": lang,
        "items": items,
        "support_src_path": str(sup_src_path),
        "support_tgt_path": str(sup_tgt_path),
        "meta": split_meta,
    }


def _aggregate_epistemic_summary(per_lang: dict[str, dict[str, Any]], langs: Sequence[str]) -> dict[str, Any]:
    out = _aggregate_across_langs(per_lang, langs)
    ep_keys = [
        "blank_verse_pct",
        "total_blanks_emitted",
        "oov_blank_precision",
        "oov_blank_recall",
        "oov_blank_f1",
    ]
    rows = [per_lang[l] for l in langs if l in per_lang]
    for ek in ep_keys:
        vals = [float(r["epistemic"][ek]) for r in rows if "epistemic" in r and ek in r["epistemic"]]
        if vals:
            out[f"ep_{ek}"] = round(float(np.mean(vals)), 4 if "blank_" not in ek or "pct" not in ek else 2)
    return out


def run_iter4_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    if args.arms:
        arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    else:
        arms = list(DEFAULT_1JN_ARMS if args.book == "1JN" else DEFAULT_PHM_ARMS)
    model_specs = [x.strip() for x in args.models.split(",") if x.strip()]

    corpus_dir = Path(args.corpus_dir)
    manifest_root = Path(args.manifest_dir)

    print(f"[Setup][{args.book}] Loading zero-leakage splits for {langs}...", flush=True)
    splits: dict[str, dict[str, Any]] = {
        l: prepare_book_split(l, args.book, corpus_dir, manifest_root, args.n_per_lang)
        for l in langs
    }

    planner = ShuntHybridPlanner(
        checkpoint_path=args.shunt_ckpt if Path(args.shunt_ckpt).exists() else None,
        device=args.device,
        tok_mode="sfl_skippheme",
        num_rounds=6,
        blank_thresh=0.55,
        ablate_register=True,
        ablate_rel_bias=True,
        support_cache_dir=args.support_cache_dir or None,
    )

    lang_shared: dict[str, dict[str, Any]] = {}
    b_pure_per_lang: dict[str, dict[str, Any]] = {}
    prompt_builder = PromptBuilder()

    for l in langs:
        sp = splits[l]
        items = sp["items"]
        sup_src = Path(sp["support_src_path"]).read_text(encoding="utf-8").splitlines()
        sup_tgt = Path(sp["support_tgt_path"]).read_text(encoding="utf-8").splitlines()
        support_vocab = {w for txt in sup_tgt for w in _surface_words(txt)}

        vrefs = [it["item_id"] for it in items]
        src_texts = [it["source_text"] for it in items]
        refs = [it["target_text"] for it in items]

        selector = ExampleSelector(
            source_file=sp["support_src_path"],
            target_file=sp["support_tgt_path"],
            n_semantic=5,
            n_coverage=5,
        )

        plan, support_model = planner.plan_book(
            book=args.book,
            vrefs=vrefs,
            src_texts=src_texts,
            support_src=sup_src,
            support_tgt=sup_tgt,
        )

        base_prompts: list[str] = []
        guided_full_prompts: list[str] = []
        guided_lite_prompts: list[str] = []
        ex_targets_per_verse: list[list[str]] = []

        for idx_v, it in enumerate(items):
            examples = selector.select(it["source_text"], exclude_idx=None)
            req = TranslationRequest(
                item_id=it["item_id"],
                source_text=it["source_text"],
                semantic_examples=tuple(e for e in examples if e.selection_method == "semantic"),
                coverage_examples=tuple(e for e in examples if e.selection_method == "coverage"),
                attested_vocab=frozenset(support_vocab),
                unk_spans=(),
                grammar_str="",
                prompt="",
            )
            bp = prompt_builder.build(req)
            base_prompts.append(bp)
            guided_full_prompts.append(
                format_shunt_guided_prompt(bp, plan, idx_v, include_draft_vocab=True)
            )
            guided_lite_prompts.append(
                format_shunt_guided_prompt(bp, plan, idx_v, include_draft_vocab=False)
            )
            ex_targets_per_verse.append([e.target for e in examples])

        lang_shared[l] = {
            "vrefs": vrefs,
            "src_texts": src_texts,
            "refs": refs,
            "sup_src": sup_src,
            "sup_tgt": sup_tgt,
            "support_vocab": support_vocab,
            "plan": plan,
            "support_model": support_model,
            "base_prompts": base_prompts,
            "guided_full_prompts": guided_full_prompts,
            "guided_lite_prompts": guided_lite_prompts,
            "ex_targets_per_verse": ex_targets_per_verse,
        }

        if "B_pure" in arms:
            b_wall = plan.planning_ms / 1000.0
            bm = _score_hypotheses(
                src_texts=src_texts,
                hyps=plan.shunt_clean_drafts,
                refs=refs,
                example_targets_per_verse=ex_targets_per_verse,
                support_targets=sup_tgt,
                support_vocab=support_vocab,
                support_model=support_model,
                wall_sec=b_wall,
            )
            ep_b = compute_surface_epistemic_metrics(
                src_texts,
                plan.shunt_annot_drafts,
                refs,
                support_model,
                support_surface_vocab=support_vocab,
            )
            ep_b.pop("clean_hyp_texts", None)
            bm["epistemic"] = ep_b
            bm["planning_ms"] = round(plan.planning_ms, 2)
            bm["support_fit_ms"] = round(plan.support_fit_ms, 2)
            bm["shunt_infer_ms"] = round(plan.shunt_infer_ms, 2)
            bm["shunt_book_infer_sec"] = round(plan.shunt_infer_ms / 1000.0, 4)
            bm["blank_rate"] = round(plan.blank_rate, 4)
            sample_idxs = sorted(set([0, min(9, len(vrefs) - 1), min(17, len(vrefs) - 1), len(vrefs) // 2]))[:3]
            bm["samples"] = {
                vrefs[idx_s]: {
                    "src": src_texts[idx_s],
                    "ref": refs[idx_s],
                    "hyp": plan.shunt_clean_drafts[idx_s],
                    "annot": plan.shunt_annot_drafts[idx_s],
                }
                for idx_s in sample_idxs
            }
            b_pure_per_lang[l] = bm
            print(
                f"[B_pure][{args.book}][{l}] n={len(vrefs)} chrF++={bm['chrf_pp']:.2f} "
                f"TermCons={bm['term_cons']:.3f} OOV={bm['oov_word_pct']:.1f}% "
                f"blankF1={ep_b['oov_blank_f1']:.3f} fit={bm['support_fit_ms']:.0f}ms "
                f"infer={bm['shunt_infer_ms']:.0f}ms",
                flush=True,
            )

    payload: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "book": args.book,
        "device": args.device,
        "languages": langs,
        "max_tokens": args.max_tokens,
        "max_draft_len": args.max_draft_len,
        "zipf_core_k": args.zipf_core,
        "compact_active_rows": not args.disable_compaction,
        "B_pure": {
            "summary": _aggregate_epistemic_summary(b_pure_per_lang, langs),
            "per_lang": {l: _strip_per_verse_from_summary(m) for l, m in b_pure_per_lang.items()},
        }
        if "B_pure" in arms
        else {},
        "models": {},
    }

    stack_a_arms = [a for a in arms if a != "B_pure"]

    for m_spec in model_specs:
        m_path = MODEL_PRESETS.get(m_spec, m_spec)
        print(f"\n[Model] Loading {m_spec} ({m_path})...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(m_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            m_path, dtype=torch.bfloat16, local_files_only=True
        ).to(args.device)
        model.eval()
        model_num_params = sum(p.numel() for p in model.parameters())

        if args.batch_size > 0:
            model_batch_size = int(args.batch_size)
        elif model_num_params > 2_500_000_000:
            model_batch_size = 9
        elif args.book == "1JN":
            model_batch_size = 35
        else:
            model_batch_size = 25

        print(
            f"[Model] {m_spec}: {model_num_params/1e9:.2f}B params, micro_batch_size={model_batch_size}, "
            f"compact_active_rows={not args.disable_compaction}",
            flush=True,
        )

        extra_stop_ids: list[int] = []
        for tok_str in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if tid is not None and isinstance(tid, int) and tid >= 0:
                extra_stop_ids.append(tid)

        decoder = FastBatchedMacroDecoder(
            model,
            tokenizer,
            device=args.device,
            max_draft_len=args.max_draft_len,
            max_new_tokens=args.max_tokens,
            beam_width=4,
            repeat_macro_penalty=1.0,
            compact_active_rows=not args.disable_compaction,
        )

        # Steady-state CUDA warmup before timing
        dummy_idx = MacroUnitIndex.build_language_base(
            ["hola mundo."], tokenizer, max_words=50, use_sfl_skipgrams=False, extra_stop_ids=extra_stop_ids
        )
        warm_prompt = ("English: Paul a prisoner.\nTarget: Pablo prisionero.\n" * 6) + "[Translation]:"
        _ = decoder.decode_batch([warm_prompt] * 4, [dummy_idx] * 4, mode="M0", max_tokens=4)
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        decoder._compiled_cache.clear()

        model_arms_per_lang: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in stack_a_arms}
        adaptive_decisions: dict[str, dict[str, Any]] = {}

        for l in langs:
            ls = lang_shared[l]
            sup_tgt = ls["sup_tgt"]
            plan = ls["plan"]
            ex_tgts_all = ls["ex_targets_per_verse"]
            vrefs = ls["vrefs"]

            fertility = compute_script_bpe_fertility(sup_tgt, tokenizer)
            chosen_adaptive = select_adaptive_hybrid_mode(fertility, model_num_params)
            adaptive_decisions[l] = {
                "script_bpe_fertility": round(fertility, 3),
                "chosen_mode": chosen_adaptive,
            }

            need_6k = any(a in ("A_M1", "A_M2", "A_M3a", "A_M0") for a in stack_a_arms)
            indices_6k: list[MacroUnitIndex] = []
            idx_6k_ms = 0.0

            batch_retrieved_words = sorted({
                w
                for ex_list in ex_tgts_all
                for txt in ex_list
                for w in _surface_words(txt)
            })
            t_idx = time.perf_counter()
            base_6k = MacroUnitIndex.build_language_base(
                sup_tgt,
                tokenizer,
                max_words=6000,
                max_corpus_ngrams=1500,
                min_corpus_ngram_freq=3,
                use_sfl_skipgrams=True,
                extra_stop_ids=extra_stop_ids,
                extra_words=batch_retrieved_words,
            )
            idx_6k_ms = (time.perf_counter() - t_idx) * 1000.0
            if need_6k:
                indices_6k = [
                    base_6k.with_retrieved_examples(ex_tgts_all[v], tokenizer)
                    for v in range(len(vrefs))
                ]

            t_pr = time.perf_counter()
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
            pruned_build_ms = (time.perf_counter() - t_pr) * 1000.0
            mean_pruned_words = float(np.mean([len(idx.attested_vocab) for idx in indices_pruned]))

            indices_epistemic: list[MacroUnitIndex] = []
            prompts_epistemic: list[str] = []
            if "H3_epistemic" in stack_a_arms:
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
                prompts_epistemic = [
                    format_shunt_guided_prompt(
                        ls["base_prompts"][v],
                        plan,
                        v,
                        include_draft_vocab=(chosen_adaptive == "H2"),
                        include_epistemic_blanks=True,
                    )
                    for v in range(len(vrefs))
                ]

            for arm in stack_a_arms:
                # Avoid duplicate GPU run if H3_adaptive resolves to an already-evaluated arm
                if arm == "H3_adaptive" and chosen_adaptive in model_arms_per_lang and l in model_arms_per_lang[chosen_adaptive]:
                    m_copy = dict(model_arms_per_lang[chosen_adaptive][l])
                    m_copy["adaptive_chosen_mode"] = chosen_adaptive
                    m_copy["script_bpe_fertility"] = round(fertility, 3)
                    model_arms_per_lang[arm][l] = m_copy
                    print(
                        f"[{m_spec}][H3_adaptive->{chosen_adaptive}][{args.book}][{l}] "
                        f"chrF++={m_copy['chrf_pp']:.2f} TermCons={m_copy['term_cons']:.3f} "
                        f"dec={m_copy['decode_tok_per_sec']:.0f} tok/s wall={m_copy['wall_sec']:.2f}s (reused)",
                        flush=True,
                    )
                    continue

                if arm in ("H1", "H2_lite", "H2", "H3_adaptive"):
                    eff_mode = chosen_adaptive if arm == "H3_adaptive" else arm
                    dec_mode = "M3a"
                    arm_indices = indices_pruned
                    if eff_mode == "H1":
                        arm_prompts = ls["base_prompts"]
                    elif eff_mode == "H2_lite":
                        arm_prompts = ls["guided_lite_prompts"]
                    else:
                        arm_prompts = ls["guided_full_prompts"]
                elif arm == "H3_epistemic":
                    dec_mode = "M3a"
                    arm_indices = indices_epistemic
                    arm_prompts = prompts_epistemic
                else:
                    dec_mode = arm
                    arm_indices = indices_6k
                    arm_prompts = ls["base_prompts"]

                bres: BatchedMacroDecodeResult = decoder.decode_batch(
                    arm_prompts,
                    arm_indices,
                    mode=dec_mode,
                    max_tokens=args.max_tokens,
                    retrieved_examples_per_verse=ex_tgts_all,
                    batch_size=model_batch_size,
                )
                raw_hyps = [r.text for r in bres.results]
                out_toks = [r.tokens_generated for r in bres.results]
                v_passes = [r.forward_passes for r in bres.results]
                agg_acc: collections.Counter[str] = collections.Counter()
                for r in bres.results:
                    agg_acc.update(r.macro_accepts_by_type)

                ep_stats = None
                hyps_for_score = raw_hyps
                if arm == "H3_epistemic":
                    ep_stats = compute_surface_epistemic_metrics(
                        ls["src_texts"],
                        raw_hyps,
                        ls["refs"],
                        ls["support_model"],
                        support_surface_vocab=ls["support_vocab"],
                    )
                    hyps_for_score = ep_stats.pop("clean_hyp_texts")

                m = _score_hypotheses(
                    src_texts=ls["src_texts"],
                    hyps=hyps_for_score,
                    refs=ls["refs"],
                    example_targets_per_verse=ex_tgts_all,
                    support_targets=sup_tgt,
                    support_vocab=ls["support_vocab"],
                    support_model=ls["support_model"],
                    wall_sec=bres.wall_time_s,
                    output_tokens=out_toks,
                    verse_passes=v_passes,
                    gpu_forward_calls=bres.gpu_forward_calls,
                    prefill_time_s=bres.prefill_time_s,
                    macro_accepts_by_type=dict(agg_acc),
                )
                m["index_build_ms"] = round(
                    pruned_build_ms if arm.startswith("H") else idx_6k_ms, 2
                )
                if arm.startswith("H"):
                    m["mean_pruned_vocab_words"] = round(mean_pruned_words, 1)
                if arm == "H3_adaptive":
                    m["adaptive_chosen_mode"] = chosen_adaptive
                    m["script_bpe_fertility"] = round(fertility, 3)
                if ep_stats is not None:
                    m["epistemic"] = ep_stats

                sample_idxs = sorted(set([0, min(9, len(vrefs) - 1), min(17, len(vrefs) - 1)]))
                m["samples"] = {
                    vrefs[idx_s]: {
                        "src": ls["src_texts"][idx_s],
                        "ref": ls["refs"][idx_s],
                        "hyp": raw_hyps[idx_s],
                    }
                    for idx_s in sample_idxs
                }
                model_arms_per_lang[arm][l] = m

                extra = ""
                if arm == "H3_epistemic" and ep_stats is not None:
                    extra += f" blanks={ep_stats['total_blanks_emitted']} blankF1={ep_stats['oov_blank_f1']:.3f}"
                elif arm == "H3_adaptive":
                    extra += f" ({chosen_adaptive}, fert={fertility:.2f})"
                print(
                    f"[{m_spec}][{arm}][{args.book}][{l}] chrF++={m['chrf_pp']:.2f} "
                    f"BLEU={m['bleu']:.2f} TermCons={m['term_cons']:.3f} OOV={m['oov_word_pct']:.1f}% "
                    f"dec={m['decode_tok_per_sec']:.0f} e2e={m['aggregate_tok_per_sec']:.0f} tok/s "
                    f"tpp={m['tokens_per_pass']:.2f} wall={m['wall_sec']:.2f}s{extra}",
                    flush=True,
                )

        paired_cis: dict[str, Any] = {}
        for a, b in [
            ("H2_lite", "A_M3a"),
            ("H3_adaptive", "A_M3a"),
            ("H3_adaptive", "H1"),
            ("H3_adaptive", "H2"),
            ("H3_adaptive", "B_pure"),
            ("H3_epistemic", "A_M3a"),
        ]:
            a_langs = b_pure_per_lang if a == "B_pure" else model_arms_per_lang.get(a)
            b_langs = b_pure_per_lang if b == "B_pure" else model_arms_per_lang.get(b)
            if a_langs and b_langs:
                paired_cis[f"{a}_vs_{b}"] = _bootstrap_arm_pair(a_langs, b_langs, langs)

        payload["models"][m_spec] = {
            "model_path": m_path,
            "num_params": model_num_params,
            "micro_batch_size": model_batch_size,
            "adaptive_decisions": adaptive_decisions,
            "arms": {
                arm: {
                    "summary": (
                        _aggregate_epistemic_summary(model_arms_per_lang[arm], langs)
                        if arm == "H3_epistemic"
                        else _aggregate_across_langs(model_arms_per_lang[arm], langs)
                    ),
                    "per_lang": {
                        l: _strip_per_verse_from_summary(m)
                        for l, m in model_arms_per_lang[arm].items()
                    },
                }
                for arm in stack_a_arms
            },
            "paired_bootstrap_ci": paired_cis,
        }

        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        del decoder, model, tokenizer
        gc.collect()
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Done][{args.book}] Wrote results to {out_path}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--book", default="PHM", choices=["PHM", "1JN"])
    parser.add_argument("--models", default="qwen2.5-1.5b,qwen3-4b")
    parser.add_argument("--langs", default="spa,aii,nlx,juy,sus,ttc")
    parser.add_argument("--arms", default="")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--n-per-lang", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--max-draft-len", type=int, default=4)
    parser.add_argument("--zipf-core", type=int, default=200)
    parser.add_argument("--disable-compaction", action="store_true")
    parser.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    parser.add_argument(
        "--manifest-dir",
        default="/home/clear/frontierrnd/slipstream-bench/runs/manifests",
    )
    parser.add_argument(
        "--support-cache-dir",
        default="/home/clear/frontierrnd/slipstream-bench/runs/support_cache",
    )
    parser.add_argument(
        "--shunt-ckpt",
        default="/home/clear/frontierrnd/slipstream-bench/runs/checkpoints/cumulative_iter3_sfl_ctx.pt",
    )
    parser.add_argument(
        "--out-json",
        default="/home/clear/frontierrnd/slipstream-bench/runs/iter4_results.json",
    )
    args = parser.parse_args()
    run_iter4_benchmark(args)


if __name__ == "__main__":
    main()
