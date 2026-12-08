#!/usr/bin/env python3
"""Benchmark Pure Stack B vs. Ultra-Fast Batched Stack A (v3) vs. Stack B x Stack A Hybrid.

Evaluates on the frozen 6-language zero-leakage ``english-nt-complete-v1`` PHM panel
(``spa``, ``aii``, ``nlx``, ``juy``, ``sus``, ``ttc``; ``n=25``/lang = 150 verses/arm)
on ``hermes-linux`` GPU 1 using cached pure-attention local models.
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
    compute_surface_term_consistency,
    format_shunt_guided_prompt,
)
from constrained_translation.text_normalize import normalize_source_units
from metrics.chrf import chrF_plus_plus
from scripts.constrained_translation.run_hermes_benchmark import (
    DEFAULT_CORPUS_DIR,
    PANEL_LANGUAGES,
    _corpus_bleu,
    _paired_bootstrap_ci,
    _word_levenshtein,
    prepare_language_split,
)
from shunt_diffusion.metrics import char_ngrams


MODEL_PRESETS: dict[str, str] = {
    "qwen2.5-1.5b": (
        "/home/clear/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/"
        "snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    ),
    "qwen3-4b": (
        "/home/clear/.cache/huggingface/hub/models--Qwen--Qwen3-4B/"
        "snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
    ),
}

DEFAULT_ARMS = ["B_pure", "A_M0", "A_M1", "A_M2", "A_M3a", "A_M3b", "H1", "H2"]


def _bounded_support_jaccard(
    hyps: Sequence[str],
    support_targets: Sequence[str],
    max_support_check: int = 400,
) -> float:
    """Fast Rosetta Rule 3 non-cloning check against up to 400 support sentences."""
    if not hyps or not support_targets:
        return 0.0
    step = max(1, len(support_targets) // max_support_check)
    sampled = [t for t in support_targets[::step] if t.strip()][:max_support_check]
    sup_grams = [char_ngrams(t, 4) for t in sampled]
    max_j = 0.0
    for h in hyps:
        dg = char_ngrams(h, 4)
        if not dg:
            continue
        for sg in sup_grams:
            if not sg:
                continue
            inter = len(dg & sg)
            if inter == 0:
                continue
            j = inter / float(len(dg | sg))
            if j > max_j:
                max_j = j
    return float(max_j)


def _score_hypotheses(
    *,
    src_texts: Sequence[str],
    hyps: Sequence[str],
    refs: Sequence[str],
    example_targets_per_verse: Sequence[Sequence[str]],
    support_targets: Sequence[str],
    support_vocab: set[str],
    support_model: Any,
    wall_sec: float,
    output_tokens: Sequence[int] = (),
    verse_passes: Sequence[int] = (),
    gpu_forward_calls: int = 0,
    prefill_time_s: float = 0.0,
    macro_accepts_by_type: dict[str, int] | None = None,
) -> dict[str, Any]:
    chrf_scores: list[float] = []
    wer_scores: list[float] = []
    oov_rates: list[float] = []
    max_ex_jaccards: list[float] = []

    for h, r, ex_tgts in zip(hyps, refs, example_targets_per_verse):
        clean_h = (h or "").strip()
        chrf_scores.append(100.0 * chrF_plus_plus(clean_h, r) if clean_h else 0.0)
        hw = _surface_words(clean_h)
        rw = _surface_words(r)
        if rw:
            wer_scores.append(_word_levenshtein(hw, rw) / len(rw))
        if hw:
            oov_rates.append(sum(1 for w in hw if w not in support_vocab) / len(hw))
        else:
            oov_rates.append(0.0)
        if clean_h and ex_tgts:
            max_ex_jaccards.append(max(char_4gram_jaccard(clean_h, et) for et in ex_tgts))
        else:
            max_ex_jaccards.append(0.0)

    term_cons = compute_surface_term_consistency(
        src_texts, hyps, support_model, min_verses=2
    )
    sup_jacc = _bounded_support_jaccard(hyps, support_targets)

    total_toks = int(sum(output_tokens)) if output_tokens else sum(len(_surface_words(h)) for h in hyps)
    total_vp = int(sum(verse_passes)) if verse_passes else len(hyps)

    decode_sec = max(1e-6, wall_sec - prefill_time_s)
    out: dict[str, Any] = {
        "n": len(hyps),
        "chrf_pp": round(float(np.mean(chrf_scores)), 3),
        "chrf_per_verse": [round(float(x), 4) for x in chrf_scores],
        "bleu": round(_corpus_bleu(hyps, refs), 3),
        "term_cons": round(float(term_cons), 4),
        "word_edit_rate": round(float(np.mean(wer_scores)) if wer_scores else 1.0, 4),
        "oov_word_pct": round(100.0 * float(np.mean(oov_rates)), 2),
        "mean_max_ex_jaccard": round(float(np.mean(max_ex_jaccards)), 4),
        "support_char4_jaccard": round(float(sup_jacc), 4),
        "wall_sec": round(float(wall_sec), 4),
        "prefill_sec": round(float(prefill_time_s), 4),
        "verses_per_sec": round(len(hyps) / max(1e-6, wall_sec), 2),
        "aggregate_tok_per_sec": round(total_toks / max(1e-6, wall_sec), 2),
        "decode_tok_per_sec": round(total_toks / decode_sec, 2),
        "total_output_tokens": total_toks,
        "gpu_forward_calls": int(gpu_forward_calls),
        "mean_forward_passes": round(total_vp / max(1, len(hyps)), 2),
        "tokens_per_pass": round(total_toks / max(1, total_vp), 3),
        "macro_accepts_by_type": dict(macro_accepts_by_type or {}),
    }
    return out


def _aggregate_across_langs(per_lang: dict[str, dict[str, Any]], langs: Sequence[str]) -> dict[str, Any]:
    rows = [per_lang[l] for l in langs if l in per_lang]
    if not rows:
        return {}
    scalar_keys = [
        "chrf_pp",
        "bleu",
        "term_cons",
        "word_edit_rate",
        "oov_word_pct",
        "mean_max_ex_jaccard",
        "support_char4_jaccard",
        "wall_sec",
        "prefill_sec",
        "verses_per_sec",
        "aggregate_tok_per_sec",
        "decode_tok_per_sec",
        "mean_forward_passes",
        "tokens_per_pass",
    ]
    summary: dict[str, Any] = {
        "n_total": sum(int(r.get("n", 0)) for r in rows),
    }
    for k in scalar_keys:
        vals = [float(r[k]) for r in rows if k in r]
        if vals:
            summary[k] = round(float(np.mean(vals)), 4 if "jaccard" in k or "rate" in k or "cons" in k else 2)
    # Optional fields
    for opt_k in (
        "exact_m1_match_rate",
        "m1_chrf_diff",
        "mean_pruned_vocab_words",
        "planning_ms",
        "support_fit_ms",
        "shunt_infer_ms",
        "shunt_book_infer_sec",
        "blank_rate",
    ):
        vals = [float(r[opt_k]) for r in rows if opt_k in r]
        if vals:
            summary[opt_k] = round(float(np.mean(vals)), 4 if "rate" in opt_k else 2)

    all_acc: collections.Counter[str] = collections.Counter()
    for r in rows:
        for ak, av in (r.get("macro_accepts_by_type") or {}).items():
            all_acc[ak] += int(av)
    summary["macro_accepts_by_type"] = dict(all_acc)
    summary["total_wall_sec_all_langs"] = round(sum(float(r.get("wall_sec", 0.0)) for r in rows), 3)
    return summary


def _bootstrap_arm_pair(
    arm_a_langs: dict[str, dict[str, Any]],
    arm_b_langs: dict[str, dict[str, Any]],
    langs: Sequence[str],
) -> dict[str, Any]:
    diffs: list[float] = []
    for l in langs:
        va = arm_a_langs.get(l, {}).get("chrf_per_verse") or []
        vb = arm_b_langs.get(l, {}).get("chrf_per_verse") or []
        for a_s, b_s in zip(va, vb):
            diffs.append(float(a_s) - float(b_s))
    if not diffs:
        return {"mean_delta": 0.0, "ci95": [0.0, 0.0]}
    return {
        "n": len(diffs),
        "mean_delta": round(float(np.mean(diffs)), 3),
        "ci95": [round(x, 3) for x in _paired_bootstrap_ci(diffs)],
    }


def _strip_per_verse_from_summary(obj: dict[str, Any]) -> dict[str, Any]:
    """Keep per-verse vectors out of final lightweight report JSON once CIs are computed."""
    cleaned = dict(obj)
    cleaned.pop("chrf_per_verse", None)
    return cleaned


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    model_specs = [x.strip() for x in args.models.split(",") if x.strip()]

    corpus_dir = Path(args.corpus_dir)
    manifest_root = Path(args.manifest_dir)

    # 1. Load frozen splits & support models & Stack B plans once across all models.
    print(f"[Setup] Loading frozen manifests for {langs}...", flush=True)
    splits: dict[str, dict[str, Any]] = {
        l: prepare_language_split(l, corpus_dir, manifest_root, args.n_per_lang)
        for l in langs
    }

    planner = ShuntHybridPlanner(
        checkpoint_path=args.shunt_ckpt if Path(args.shunt_ckpt).exists() else None,
        device=args.device,
        tok_mode="sfl_skippheme",
        num_rounds=6,
        blank_thresh=0.55,
        ablate_register=True,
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
            book="PHM",
            vrefs=vrefs,
            src_texts=src_texts,
            support_src=sup_src,
            support_tgt=sup_tgt,
        )

        # Build plain few-shot prompts & retrieved example targets per verse
        base_prompts: list[str] = []
        guided_prompts: list[str] = []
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
            guided_prompts.append(format_shunt_guided_prompt(bp, plan, idx_v))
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
            "guided_prompts": guided_prompts,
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
            bm["planning_ms"] = round(plan.planning_ms, 2)
            bm["support_fit_ms"] = round(plan.support_fit_ms, 2)
            bm["shunt_infer_ms"] = round(plan.shunt_infer_ms, 2)
            bm["shunt_book_infer_sec"] = round(plan.shunt_infer_ms / 1000.0, 4)
            bm["blank_rate"] = round(plan.blank_rate, 4)
            bm["book_lex_entropy"] = round(plan.book_lex_entropy, 4)
            bm["samples"] = {
                vrefs[idx_s]: {
                    "src": src_texts[idx_s],
                    "ref": refs[idx_s],
                    "hyp": plan.shunt_clean_drafts[idx_s],
                    "annot": plan.shunt_annot_drafts[idx_s],
                }
                for idx_s in (0, min(9, len(vrefs) - 1), min(17, len(vrefs) - 1))
            }
            b_pure_per_lang[l] = bm
            print(
                f"[B_pure][{l}] chrF++={bm['chrf_pp']:.2f} BLEU={bm['bleu']:.2f} "
                f"TermCons={bm['term_cons']:.3f} OOV={bm['oov_word_pct']:.1f}% "
                f"blank={bm['blank_rate']*100:.1f}% fit={bm['support_fit_ms']:.0f}ms "
                f"infer={bm['shunt_infer_ms']:.0f}ms wall={bm['wall_sec']:.3f}s",
                flush=True,
            )

    payload: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "device": args.device,
        "languages": langs,
        "n_per_lang": args.n_per_lang,
        "max_tokens": args.max_tokens,
        "max_draft_len": args.max_draft_len,
        "zipf_core_k": args.zipf_core,
        "shunt_ckpt": args.shunt_ckpt,
        "B_pure": {
            "summary": _aggregate_across_langs(b_pure_per_lang, langs),
            "per_lang": {l: _strip_per_verse_from_summary(m) for l, m in b_pure_per_lang.items()},
        }
        if "B_pure" in arms
        else {},
        "models": {},
    }

    stack_a_arms = [a for a in arms if a != "B_pure"]

    for m_spec in model_specs:
        m_path = MODEL_PRESETS.get(m_spec, m_spec)
        if args.batch_size > 0:
            model_batch_size = int(args.batch_size)
        elif any(tag in m_spec.lower() for tag in ("4b", "7b", "8b", "9b", "qwen3-4")):
            model_batch_size = 9
        else:
            model_batch_size = 25
        print(
            f"\n[Model] Loading {m_spec} ({m_path}) onto {args.device} "
            f"(micro_batch_size={model_batch_size})...",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(m_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            m_path, dtype=torch.bfloat16, local_files_only=True
        ).to(args.device)
        model.eval()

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
        )

        # Steady-state CUDA warmup (4 rows x ~128 tokens) before timing A_M0
        dummy_idx = MacroUnitIndex.build_language_base(
            ["hola mundo."], tokenizer, max_words=50, use_sfl_skipgrams=False, extra_stop_ids=extra_stop_ids
        )
        warm_prompt = ("English: Paul a prisoner of Christ Jesus.\nTarget: Pablo prisionero.\n" * 6) + "[Translation]:"
        _ = decoder.decode_batch([warm_prompt] * 4, [dummy_idx] * 4, mode="M0", max_tokens=4)
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        decoder._compiled_cache.clear()

        model_arms_per_lang: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in stack_a_arms}

        for l in langs:
            ls = lang_shared[l]
            sup_tgt = ls["sup_tgt"]
            plan = ls["plan"]
            ex_tgts_all = ls["ex_targets_per_verse"]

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
            indices_6k = [
                base_6k.with_retrieved_examples(ex_tgts_all[v], tokenizer)
                for v in range(len(ls["vrefs"]))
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
                for v in range(len(ls["vrefs"]))
            ]
            pruned_build_ms = (time.perf_counter() - t_pr) * 1000.0
            mean_pruned_words = float(np.mean([len(idx.attested_vocab) for idx in indices_pruned]))

            m1_token_ids: list[list[int]] | None = None
            m1_chrf_per_verse: list[float] | None = None

            for arm in stack_a_arms:
                if arm in ("H1", "H2"):
                    dec_mode = "M3a"
                    arm_indices = indices_pruned
                    arm_prompts = ls["base_prompts"] if arm == "H1" else ls["guided_prompts"]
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
                hyps = [r.text for r in bres.results]
                out_toks = [r.tokens_generated for r in bres.results]
                v_passes = [r.forward_passes for r in bres.results]
                agg_acc: collections.Counter[str] = collections.Counter()
                for r in bres.results:
                    agg_acc.update(r.macro_accepts_by_type)

                m = _score_hypotheses(
                    src_texts=ls["src_texts"],
                    hyps=hyps,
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
                    pruned_build_ms if arm in ("H1", "H2") else idx_6k_ms, 2
                )
                if arm in ("H1", "H2"):
                    m["mean_pruned_vocab_words"] = round(mean_pruned_words, 1)

                if arm == "A_M1":
                    m1_token_ids = [r.token_ids for r in bres.results]
                    m1_chrf_per_verse = list(m["chrf_per_verse"])
                if arm in ("A_M2", "A_M3a") and m1_token_ids is not None:
                    exact_matches = sum(
                        1 for r, r1_ids in zip(bres.results, m1_token_ids) if r.token_ids == r1_ids
                    )
                    m["exact_m1_match_rate"] = round(exact_matches / max(1, len(bres.results)), 4)
                    if m1_chrf_per_verse is not None:
                        m["m1_chrf_diff"] = round(
                            float(
                                np.mean(
                                    [
                                        abs(a_c - b_c)
                                        for a_c, b_c in zip(m["chrf_per_verse"], m1_chrf_per_verse)
                                    ]
                                )
                            ),
                            4,
                        )

                vrefs = ls["vrefs"]
                m["samples"] = {
                    vrefs[idx_s]: {
                        "src": ls["src_texts"][idx_s],
                        "ref": ls["refs"][idx_s],
                        "hyp": hyps[idx_s],
                    }
                    for idx_s in (0, min(9, len(vrefs) - 1), min(17, len(vrefs) - 1))
                }
                model_arms_per_lang[arm][l] = m

                extra_info = ""
                if "exact_m1_match_rate" in m:
                    extra_info += f" M1eq={m['exact_m1_match_rate']*100:.0f}%"
                if "mean_pruned_vocab_words" in m:
                    extra_info += f" vocab={m['mean_pruned_vocab_words']:.0f}"
                print(
                    f"[{m_spec}][{arm}][{l}] chrF++={m['chrf_pp']:.2f} BLEU={m['bleu']:.2f} "
                    f"TermCons={m['term_cons']:.3f} OOV={m['oov_word_pct']:.1f}% "
                    f"dec={m['decode_tok_per_sec']:.0f} e2e={m['aggregate_tok_per_sec']:.0f} tok/s "
                    f"tpp={m['tokens_per_pass']:.2f} wall={m['wall_sec']:.2f}s{extra_info}",
                    flush=True,
                )

        # Compute summaries + paired CIs for this model
        paired_cis: dict[str, Any] = {}
        for a, b in [
            ("A_M1", "A_M0"),
            ("A_M3b", "A_M1"),
            ("H1", "A_M3a"),
            ("H2", "A_M3a"),
            ("H2", "B_pure"),
            ("H1", "B_pure"),
        ]:
            a_langs = b_pure_per_lang if a == "B_pure" else model_arms_per_lang.get(a)
            b_langs = b_pure_per_lang if b == "B_pure" else model_arms_per_lang.get(b)
            if a_langs and b_langs:
                paired_cis[f"{a}_vs_{b}"] = _bootstrap_arm_pair(a_langs, b_langs, langs)

        payload["models"][m_spec] = {
            "model_path": m_path,
            "micro_batch_size": model_batch_size,
            "arms": {
                arm: {
                    "summary": _aggregate_across_langs(model_arms_per_lang[arm], langs),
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
    print(f"\n[Done] Wrote results to {out_path}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="qwen2.5-1.5b,qwen3-4b")
    parser.add_argument("--langs", default="spa,aii,nlx,juy,sus,ttc")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--n-per-lang", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--max-draft-len", type=int, default=4)
    parser.add_argument("--zipf-core", type=int, default=200)
    parser.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    parser.add_argument(
        "--manifest-dir",
        default="/home/clear/frontierrnd/slipstream-bench/runs/manifests",
    )
    parser.add_argument(
        "--shunt-ckpt",
        default="/home/clear/frontierrnd/slipstream-bench/runs/checkpoints/cumulative_iter3_sfl_ctx.pt",
    )
    parser.add_argument(
        "--out-json",
        default="/home/clear/frontierrnd/slipstream-bench/runs/hybrid_fast_benchmark_results.json",
    )
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
