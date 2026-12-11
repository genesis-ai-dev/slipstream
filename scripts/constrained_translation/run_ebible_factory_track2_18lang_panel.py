#!/usr/bin/env python3
"""Track 2: Full 18-Language eBible Factory Panel Confirmation (Iter 5).

Evaluates across ALL 18 frozen languages in ``panels/english-nt-complete-v1/selected.json``:
  - 3 High-resource anchors: deu (Latin), spa (Latin), hin (Devanagari)
  - 15 Genealogically distinct sparse languages across all 6 macroareas & 5 scripts:
      vid, dif, hlt, vmy, kue, gun, aii (Syriac), nlx (Devanagari),
      juy (Odia), sus (Arabic), cuk, ttc, att, bvr, ter

Zero-leakage split per language:
  - Held-out: all valid aligned verses in ``PHM`` (~25/lang -> ~450 total)
  - Approved pool: all other valid NT verses (excluding ``PHM`` and any
    normalized-source-equivalent verses)
  - Retrieval: official ``ebiblebench.retrieval.BranchingBM25`` (k=8) strictly on
    the approved pool.

Arms (all scored with ``ebiblebench.metrics.TranslationScorer`` + Slipstream checks):
  1. ``B_pure``              (1.8M Stack B Iter 3 neural diffuser)
  2. ``A_M3a``               (Qwen2.5-1.5B + Stack A batched M3a, unpruned 6k trie)
  3. ``H1``                  (Qwen2.5-1.5B + Stack B pruned trie + locks, no prompt clutter)
  4. ``H2``                  (Qwen2.5-1.5B + Stack B pruned trie + glossary + draft vocab)
  5. ``H3_adaptive_v5``      (Zero-leakage Iter 5 router: H1 if fert<=1.8 else H2)
  6. ``H3_epistemic``        (Adaptive H1/H2 + calibrated [___:concept] abstention)
  7. ``qwen4_35b_raw``       (Live Qwen4-35B-A3B via llama-server:5801, factory prompt)
  8. ``qwen4_35b_shunt_guided`` (Live Qwen4-35B-A3B + Stack B [Book glossary] & [Draft vocabulary])
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_FACTORY_DIR = Path("/home/clear/frontierrnd/ebible-benchmark-factory")
DEFAULT_CORPUS_DIR = Path("/home/clear/frontierrnd/ebible-corpus")
DEFAULT_CHECKPOINT = Path(
    "/home/clear/frontierrnd/slipstream-bench/runs/checkpoints/cumulative_iter3_sfl_ctx.pt"
)
DEFAULT_OUT_DIR = Path(
    "/home/clear/frontierrnd/slipstream-bench/runs/ebible_factory_iter5"
)
DEFAULT_LLAMA_URL = "http://127.0.0.1:5801/v1/chat/completions"

from constrained_translation.experiment.manifest import _passes_filters
from constrained_translation.fast_macro_decoder import FastBatchedMacroDecoder
from constrained_translation.macro_speculator import MacroUnitIndex, _surface_words
from constrained_translation.prompt_builder import PromptBuilder
from constrained_translation.protocol import AlignedExample, TranslationRequest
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
from scripts.constrained_translation.run_hermes_benchmark import NT_BOOKS_SET
from scripts.constrained_translation.run_hybrid_fast_benchmark import (
    MODEL_PRESETS,
    _bounded_support_jaccard,
)
from scripts.constrained_translation.run_ebible_factory_track1_low_resource_panel import (
    _call_llama_server,
    _compute_oov_pct,
    _decode_with_oom_fallback,
    _hierarchical_paired_bootstrap,
    _inject_shunt_into_ebible_messages,
    _pick_safe_batch_size,
)


def _import_ebiblebench(factory_dir: Path):
    src_dir = factory_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from ebiblebench.corpus import CorpusPair
    from ebiblebench.metrics import TranslationScorer
    from ebiblebench.prompts import parse_tagged_output
    from ebiblebench.retrieval import BranchingBM25

    return CorpusPair, TranslationScorer, parse_tagged_output, BranchingBM25


def prepare_panel_language_data(
    lang_meta: dict[str, Any],
    corpus_dir: Path,
    splits_cache_dir: Path,
    CorpusPair,
    BranchingBM25,
    *,
    book: str = "PHM",
    k_examples: int = 8,
) -> dict[str, Any]:
    """Load zero-leakage PHM held-out + NT support pool + frozen BranchingBM25 retrieval."""
    code = str(lang_meta["code"])
    cache_path = splits_cache_dir / f"{code}_{book.lower()}_k{k_examples}.json"
    source_path = corpus_dir / "eng-engULB.txt"
    target_path = corpus_dir / str(lang_meta["target_file"])
    vref_path = corpus_dir / "vref.txt"

    corpus = CorpusPair.load(source_path, target_path, vref_path)
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return {"corpus": corpus, **data}

    heldout_rows: list[int] = []
    other_nt_rows: list[int] = []
    for idx in corpus.valid_indices:
        vref = corpus.verse_references[idx].strip()
        bk = vref.split()[0] if vref else ""
        if bk not in NT_BOOKS_SET:
            continue
        ok, _ = _passes_filters(corpus.source_lines[idx], corpus.target_lines[idx])
        if not ok:
            continue
        if bk == book:
            heldout_rows.append(idx)
        else:
            other_nt_rows.append(idx)

    if len(heldout_rows) < 15:
        raise RuntimeError(
            f"Language {code} has only {len(heldout_rows)} valid verses in {book} (< 15)."
        )

    heldout_src_seqs = {
        tuple(normalize_source_units(corpus.source_lines[i])) for i in heldout_rows
    }
    support_indices: list[int] = []
    excluded_equiv = 0
    for idx in other_nt_rows:
        if tuple(normalize_source_units(corpus.source_lines[idx])) in heldout_src_seqs:
            excluded_equiv += 1
            continue
        support_indices.append(idx)

    assert set(heldout_rows).isdisjoint(set(support_indices)), "Zero-leakage check failed!"

    retriever = BranchingBM25(corpus, coverage_weight=0.5, max_restarts=3)
    items: list[dict[str, Any]] = []
    for idx in heldout_rows:
        hits = retriever.search_by_index(
            idx,
            k_examples,
            allowed_indices=support_indices,
        )
        ex_indices = [int(h.index) for h in hits]
        assert set(ex_indices).issubset(set(support_indices)), "Retrieval leakage!"
        items.append(
            {
                "unit_id": f"{code}|{corpus.verse_references[idx].strip()}|line-{idx+1}",
                "verse_reference": corpus.verse_references[idx].strip(),
                "target_index": int(idx),
                "source_text": corpus.source_lines[idx].strip(),
                "reference_text": corpus.target_lines[idx].strip(),
                "example_indices": ex_indices,
            }
        )

    payload = {
        "code": code,
        "meta": lang_meta,
        "book": book,
        "n_heldout": len(items),
        "n_support": len(support_indices),
        "excluded_source_equiv": excluded_equiv,
        "support_indices": support_indices,
        "items": items,
    }
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"corpus": corpus, **payload}


def _score_verse_list(
    *,
    code: str,
    arm: str,
    model_label: str,
    meta: dict[str, Any],
    items: Sequence[dict[str, Any]],
    hyps: Sequence[str],
    raw_outputs: Sequence[str],
    sup_vocab_low: set[str],
    sup_tgt: Sequence[str],
    support_model: Any,
    scorer: Any,
    wall_sec: float,
    completion_tokens_list: Sequence[int] = (),
    errors_list: Sequence[str] = (),
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute ebiblebench + Slipstream per-verse rows and language aggregate summary."""
    src_texts = [str(it["source_text"]) for it in items]
    refs = [str(it["reference_text"]) for it in items]
    ex_targets = []  # caller scores corpus/verse stats below

    rows: list[dict[str, Any]] = []
    chrf_l: list[float] = []
    bleu_l: list[float] = []
    ter_l: list[float] = []
    edits_l: list[float] = []
    oov_l: list[float] = []
    failures = 0

    for i, it in enumerate(items):
        hyp = hyps[i]
        ref = refs[i]
        err = errors_list[i] if i < len(errors_list) else ("" if hyp.strip() else "Empty output")
        if err or not hyp.strip():
            failures += 1
        m = scorer.sentence(hyp if not err or hyp.strip() else "", ref)
        oov = _compute_oov_pct(hyp, sup_vocab_low)
        m["oov_word_pct"] = round(oov, 3)

        chrf_l.append(float(m["chrf"]))
        bleu_l.append(float(m["bleu"]))
        ter_l.append(float(m["ter"]))
        edits_l.append(float(m["capped_word_edits"]))
        oov_l.append(float(oov))

        tok_cnt = int(completion_tokens_list[i]) if i < len(completion_tokens_list) else len(_surface_words(hyp))
        rows.append(
            {
                "trial_id": f"{arm}|{it['unit_id']}",
                "unit_id": it["unit_id"],
                "arm": arm,
                "model": model_label,
                "source_text": it["source_text"],
                "reference_text": ref,
                "translated_text": hyp,
                "raw_output": raw_outputs[i] if i < len(raw_outputs) else hyp,
                "metrics": m,
                "metadata": {
                    "language_code": code,
                    "language_name": meta["name"],
                    "role": meta["role"],
                    "family": meta["family"],
                    "macroarea": meta["macroarea"],
                    "target_script": meta["script"],
                    "verse_reference": it["verse_reference"],
                    "target_index": it["target_index"],
                },
                "wall_sec": wall_sec / max(1, len(items)),
                "completion": {"completion_tokens": tok_cnt, "error": err},
            }
        )

    corpus_m = scorer.corpus(list(hyps), refs)
    term_cons = compute_surface_term_consistency(src_texts, hyps, support_model, min_verses=2)
    max_j = _bounded_support_jaccard(hyps, sup_tgt, max_support_check=300)
    tot_tok = sum(r["completion"]["completion_tokens"] for r in rows)

    summary = {
        "chrf": round(float(np.mean(chrf_l)), 4),
        "bleu": round(float(np.mean(bleu_l)), 4),
        "ter": round(float(np.mean(ter_l)), 4),
        "capped_word_edits": round(float(np.mean(edits_l)), 4),
        "corpus_chrf": round(float(corpus_m["chrf"]), 4),
        "corpus_bleu": round(float(corpus_m["bleu"]), 4),
        "oov_word_pct": round(float(np.mean(oov_l)), 3),
        "term_cons": round(float(term_cons), 4),
        "max_support_4gram_jaccard": round(float(max_j), 4),
        "failures": int(failures),
        "wall_sec": round(float(wall_sec), 3),
        "completion_tokens": int(tot_tok),
        "tok_per_sec": round(tot_tok / max(1e-6, wall_sec), 1),
    }
    if extra:
        summary.update(extra)
    return summary, rows


def _aggregate_subset(
    lang_summaries: dict[str, dict[str, dict[str, Any]]],
    langs: Sequence[str],
    arm: str,
) -> dict[str, Any]:
    present = [lg for lg in langs if arm in lang_summaries.get(lg, {})]
    if not present:
        return {}
    keys = [
        "chrf",
        "bleu",
        "ter",
        "capped_word_edits",
        "corpus_chrf",
        "corpus_bleu",
        "oov_word_pct",
        "term_cons",
        "max_support_4gram_jaccard",
        "wall_sec",
        "tok_per_sec",
    ]
    agg: dict[str, Any] = {"n_languages": len(present)}
    for k in keys:
        vals = [float(lang_summaries[lg][arm][k]) for lg in present if k in lang_summaries[lg][arm]]
        if vals:
            agg[k] = round(float(np.mean(vals)), 4)
    agg["total_failures"] = int(sum(int(lang_summaries[lg][arm]["failures"]) for lg in present))
    agg["total_wall_sec"] = round(sum(float(lang_summaries[lg][arm]["wall_sec"]) for lg in present), 2)
    if all("decode_tok_per_sec" in lang_summaries[lg][arm] for lg in present):
        agg["decode_tok_per_sec"] = round(
            float(np.mean([float(lang_summaries[lg][arm]["decode_tok_per_sec"]) for lg in present])),
            1,
        )
    if arm.startswith("H3_epistemic"):
        ep_f1s = [
            float(lang_summaries[lg][arm]["epistemic"]["oov_blank_f1"])
            for lg in present
            if "epistemic" in lang_summaries[lg][arm]
        ]
        if ep_f1s:
            agg["oov_blank_f1"] = round(float(np.mean(ep_f1s)), 4)
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2: Full 18-Lang eBible Panel Confirmation")
    parser.add_argument("--factory-dir", type=Path, default=DEFAULT_FACTORY_DIR)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--llama-url", default=DEFAULT_LLAMA_URL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--models", default="qwen2.5-1.5b,qwen3-4b")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--zipf-core", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=140)
    parser.add_argument("--languages", default="")
    parser.add_argument("--skip-qwen4", action="store_true")
    parser.add_argument("--skip-hf", action="store_true")
    parser.add_argument("--only-summarize", action="store_true")
    args = parser.parse_args()

    CorpusPair, TranslationScorer, parse_tagged_output, BranchingBM25 = _import_ebiblebench(
        args.factory_dir
    )
    from ebiblebench.prompts import translation_messages

    scorer = TranslationScorer()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    support_cache_dir = args.out_dir / "support_cache_track2"
    support_cache_dir.mkdir(parents=True, exist_ok=True)
    splits_cache_dir = args.out_dir / "track2_splits"
    splits_cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "track2_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    panel_json = json.loads(
        (args.factory_dir / "panels/english-nt-complete-v1/selected.json").read_text(encoding="utf-8")
    )
    panel_langs_all: list[dict[str, Any]] = list(panel_json["languages"])
    if args.languages.strip():
        want = {x.strip() for x in args.languages.split(",") if x.strip()}
        panel_langs = [m for m in panel_langs_all if m["code"] in want]
    else:
        panel_langs = panel_langs_all

    # Load or build splits
    lang_data: dict[str, dict[str, Any]] = {}
    for m in panel_langs:
        code = str(m["code"])
        ld = prepare_panel_language_data(
            m,
            args.corpus_dir,
            splits_cache_dir,
            CorpusPair,
            BranchingBM25,
            book="PHM",
            k_examples=8,
        )
        lang_data[code] = ld

    print(
        f"[Track 2] Prepared {len(panel_langs)} languages ("
        f"{sum(d['n_heldout'] for d in lang_data.values())} total held-out PHM verses).",
        flush=True,
    )

    if not args.only_summarize:
        # Step A: Stack B Iter 3 plans (always needed for B_pure, Hybrid 1.5B, and Qwen4 guided)
        planner = ShuntHybridPlanner(
            checkpoint_path=str(args.checkpoint) if args.checkpoint.exists() else None,
            device=args.device,
            tok_mode="sfl_skippheme",
            ablate_register=True,
            ablate_rel_bias=True,
            support_cache_dir=str(support_cache_dir),
        )

        lang_plans: dict[str, Any] = {}
        lang_sup_models: dict[str, Any] = {}
        lang_sup_data: dict[str, dict[str, Any]] = {}

        for m in panel_langs:
            code = str(m["code"])
            ld = lang_data[code]
            corpus = ld["corpus"]
            sup_indices = ld["support_indices"]
            sup_src = [corpus.source_lines[i].strip() for i in sup_indices]
            sup_tgt = [corpus.target_lines[i].strip() for i in sup_indices]
            sup_vocab = {w for line in sup_tgt for w in _surface_words(line)}
            sup_vocab_low = {w.lower() for w in sup_vocab}
            items = ld["items"]
            vrefs = [it["verse_reference"] for it in items]
            src_texts = [it["source_text"] for it in items]

            plan, sup_model = planner.plan_book(
                book=f"T2_{code}_PHM",
                vrefs=vrefs,
                src_texts=src_texts,
                support_src=sup_src,
                support_tgt=sup_tgt,
            )
            lang_plans[code] = plan
            lang_sup_models[code] = sup_model
            lang_sup_data[code] = {
                "sup_src": sup_src,
                "sup_tgt": sup_tgt,
                "sup_vocab": sup_vocab,
                "sup_vocab_low": sup_vocab_low,
            }

            # Load existing ckpt
            ckpt_path = ckpt_dir / f"{code}.json"
            ckpt = (
                json.loads(ckpt_path.read_text(encoding="utf-8"))
                if ckpt_path.exists()
                else {"code": code, "meta": m, "arms": {}, "rows": {}}
            )

            if "B_pure" not in ckpt["arms"]:
                ep_b = compute_surface_epistemic_metrics(
                    src_texts,
                    plan.shunt_annot_drafts,
                    [it["reference_text"] for it in items],
                    sup_model,
                    support_surface_vocab=sup_vocab,
                )
                ep_b.pop("clean_hyp_texts", None)
                summ_b, rows_b = _score_verse_list(
                    code=code,
                    arm="B_pure",
                    model_label="shunt_diffusion/cumulative_iter3_sfl_ctx",
                    meta=m,
                    items=items,
                    hyps=plan.shunt_clean_drafts,
                    raw_outputs=plan.shunt_annot_drafts,
                    sup_vocab_low=sup_vocab_low,
                    sup_tgt=sup_tgt,
                    support_model=sup_model,
                    scorer=scorer,
                    wall_sec=plan.planning_ms / 1000.0,
                    extra={
                        "support_fit_sec": round(plan.support_fit_ms / 1000.0, 3),
                        "shunt_infer_sec": round(plan.shunt_infer_ms / 1000.0, 3),
                        "epistemic": ep_b,
                    },
                )
                ckpt["arms"]["B_pure"] = summ_b
                ckpt["rows"]["B_pure"] = rows_b
                ckpt_path.write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")
                print(
                    f"[B_pure][{code}] chrF++={summ_b['chrf']:.2f} "
                    f"TermCons={summ_b['term_cons']:.3f} OOV={summ_b['oov_word_pct']:.1f}% "
                    f"fit={plan.support_fit_ms:.0f}ms infer={plan.shunt_infer_ms:.0f}ms",
                    flush=True,
                )

        # Step B: HF constrained arms (Qwen2.5-1.5B + Qwen3-4B)
        if not args.skip_hf:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model_specs = [m.strip() for m in args.models.split(",") if m.strip()]
            prompt_builder = PromptBuilder()

            for m_spec in model_specs:
                is_4b = "4b" in m_spec.lower()
                expected_tag = "4B" if is_4b else "1.5B"
                expected_arms = (
                    (f"A_M3a_{expected_tag}", f"H1_{expected_tag}", f"H3_adaptive_v5_{expected_tag}", f"H3_epistemic_{expected_tag}")
                    if is_4b
                    else (f"A_M3a_{expected_tag}", f"H1_{expected_tag}", f"H2_{expected_tag}", f"H3_adaptive_v5_{expected_tag}", f"H3_epistemic_{expected_tag}")
                )
                need_langs = []
                for m in panel_langs:
                    code = str(m["code"])
                    ck = json.loads((ckpt_dir / f"{code}.json").read_text(encoding="utf-8"))
                    if not all(a in ck["arms"] for a in expected_arms):
                        need_langs.append(m)

                if not need_langs:
                    continue

                bs_base = _pick_safe_batch_size(args.device, args.batch_size)
                m_path = MODEL_PRESETS.get(m_spec, m_spec)
                print(
                    f"\n[Track 2][{m_spec}] Loading ({m_path}) for {len(need_langs)} languages...",
                    flush=True,
                )
                tokenizer = AutoTokenizer.from_pretrained(m_path, local_files_only=True)
                model = AutoModelForCausalLM.from_pretrained(
                    m_path, dtype=torch.bfloat16, local_files_only=True
                ).to(args.device)
                model.eval()
                model_num_params = sum(p.numel() for p in model.parameters())
                tag = "4B" if model_num_params > 2_500_000_000 else "1.5B"
                bs_safe = min(9, bs_base) if model_num_params > 2_500_000_000 else bs_base
                print(
                    f"[Track 2][{tag}] {model_num_params/1e9:.2f}B params, micro_batch_size={bs_safe}",
                    flush=True,
                )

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
                dummy_idx = MacroUnitIndex.build_language_base(
                    ["hola mundo."],
                    tokenizer,
                    max_words=50,
                    use_sfl_skipgrams=False,
                    extra_stop_ids=extra_stop_ids,
                )
                _ = decoder.decode_batch(
                    ["English: Peace.\nTarget: Paz.\n[Translation]:"] * 2,
                    [dummy_idx] * 2,
                    mode="M0",
                    max_tokens=4,
                    batch_size=2,
                )
                decoder._compiled_cache.clear()

                for m in need_langs:
                    code = str(m["code"])
                    ld = lang_data[code]
                    corpus = ld["corpus"]
                    items = ld["items"]
                    plan = lang_plans[code]
                    sup_model = lang_sup_models[code]
                    lsd = lang_sup_data[code]
                    sup_tgt = lsd["sup_tgt"]
                    sup_vocab = lsd["sup_vocab"]
                    sup_vocab_low = lsd["sup_vocab_low"]

                    ckpt_path = ckpt_dir / f"{code}.json"
                    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))

                    fertility = compute_script_bpe_fertility(sup_tgt, tokenizer)
                    chosen_mode = select_adaptive_hybrid_mode(fertility, model_num_params)
                    ckpt.setdefault("adaptive_decisions", {})[tag] = {
                        "script_bpe_fertility": round(fertility, 3),
                        "chosen_mode": chosen_mode,
                    }
                    if tag == "1.5B":
                        ckpt["adaptive_decision"] = ckpt["adaptive_decisions"][tag]

                    ex_tgts_all: list[list[str]] = []
                    base_prompts: list[str] = []
                    guided_prompts: list[str] = []
                    ep_prompts: list[str] = []
                    for idx_v, it in enumerate(items):
                        exs = tuple(
                            AlignedExample(
                                verse_idx=int(eid),
                                source=corpus.source_lines[eid].strip(),
                                target=corpus.target_lines[eid].strip(),
                                selection_score=1.0,
                                selection_method="semantic",
                                evidence_tier=1,
                            )
                            for eid in it["example_indices"]
                        )
                        ex_tgts_all.append([e.target for e in exs])
                        req = TranslationRequest(
                            item_id=str(it["unit_id"]),
                            source_text=str(it["source_text"]),
                            semantic_examples=exs,
                            coverage_examples=(),
                            attested_vocab=frozenset(sup_vocab),
                            unk_spans=(),
                            grammar_str="",
                            prompt="",
                        )
                        bp = prompt_builder.build(req)
                        base_prompts.append(bp)
                        guided_prompts.append(
                            format_shunt_guided_prompt(bp, plan, idx_v, include_draft_vocab=True)
                        )
                        ep_prompts.append(
                            format_shunt_guided_prompt(
                                bp,
                                plan,
                                idx_v,
                                include_draft_vocab=(chosen_mode == "H2"),
                                include_epistemic_blanks=True,
                            )
                        )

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
                    indices_6k = [
                        base_6k.with_retrieved_examples(ex_tgts_all[v], tokenizer)
                        for v in range(len(items))
                    ]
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
                        for v in range(len(items))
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
                        for v in range(len(items))
                    ]

                    arm_specs = [
                        (f"A_M3a_{tag}", base_prompts, indices_6k),
                        (f"H1_{tag}", base_prompts, indices_pruned),
                    ]
                    if tag == "1.5B" or chosen_mode == "H2":
                        arm_specs.append((f"H2_{tag}", guided_prompts, indices_pruned))
                    arm_specs.append((f"H3_epistemic_{tag}", ep_prompts, indices_epistemic))

                    for arm_name, a_prompts, a_indices in arm_specs:
                        if arm_name in ckpt["arms"]:
                            continue
                        bres = _decode_with_oom_fallback(
                            decoder,
                            a_prompts,
                            a_indices,
                            mode="M3a",
                            max_tokens=args.max_tokens,
                            retrieved_examples_per_verse=ex_tgts_all,
                            batch_size=bs_safe,
                        )
                        dec_time_s = max(1e-6, bres.wall_time_s - bres.prefill_time_s)
                        dec_tok_s = float(bres.total_tokens) / dec_time_s
                        raw_hyps = [r.text for r in bres.results]
                        hyps_scored = raw_hyps
                        ep_extra: dict[str, Any] = {
                            "decode_tok_per_sec": round(dec_tok_s, 1),
                        }
                        if arm_name.startswith("H3_epistemic"):
                            ep_stat = compute_surface_epistemic_metrics(
                                [it["source_text"] for it in items],
                                raw_hyps,
                                [it["reference_text"] for it in items],
                                sup_model,
                                support_surface_vocab=sup_vocab,
                            )
                            hyps_scored = ep_stat.pop("clean_hyp_texts")
                            ep_extra["epistemic"] = ep_stat

                        summ, rows = _score_verse_list(
                            code=code,
                            arm=arm_name,
                            model_label=m_spec,
                            meta=m,
                            items=items,
                            hyps=hyps_scored,
                            raw_outputs=raw_hyps,
                            sup_vocab_low=sup_vocab_low,
                            sup_tgt=sup_tgt,
                            support_model=sup_model,
                            scorer=scorer,
                            wall_sec=bres.wall_time_s,
                            completion_tokens_list=[r.tokens_generated for r in bres.results],
                            extra=ep_extra,
                        )
                        ckpt["arms"][arm_name] = summ
                        ckpt["rows"][arm_name] = rows
                        print(
                            f"[{arm_name}][{code}] chrF++={summ['chrf']:.2f} "
                            f"TermCons={summ['term_cons']:.3f} OOV={summ['oov_word_pct']:.1f}% "
                            f"dec={summ['decode_tok_per_sec']:.0f} tok/s wall={summ['wall_sec']:.2f}s",
                            flush=True,
                        )

                    adapt_arm = f"H3_adaptive_v5_{tag}"
                    if adapt_arm not in ckpt["arms"]:
                        src_arm = f"{chosen_mode}_{tag}"
                        s_copy = dict(ckpt["arms"][src_arm])
                        s_copy["chosen_mode"] = chosen_mode
                        s_copy["script_bpe_fertility"] = round(fertility, 3)
                        rows_copy = []
                        for r in ckpt["rows"][src_arm]:
                            rc = dict(r)
                            rc["arm"] = adapt_arm
                            rc["trial_id"] = f"{adapt_arm}|{r['unit_id']}"
                            rows_copy.append(rc)
                        ckpt["arms"][adapt_arm] = s_copy
                        ckpt["rows"][adapt_arm] = rows_copy
                        print(
                            f"[{adapt_arm}->{chosen_mode}][{code}] fert={fertility:.2f} "
                            f"chrF++={s_copy['chrf']:.2f} OOV={s_copy['oov_word_pct']:.1f}%",
                            flush=True,
                        )

                    ckpt_path.write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")
                    decoder._compiled_cache.clear()
                    gc.collect()
                    if str(args.device).startswith("cuda"):
                        torch.cuda.empty_cache()

                del decoder, model, tokenizer
                gc.collect()
                if str(args.device).startswith("cuda"):
                    torch.cuda.empty_cache()

        # Step C: Live local Qwen4-35B-A3B via llama-server:5801 (raw vs Stack B-guided)
        if not args.skip_qwen4:
            from ebiblebench.retrieval import SearchResult

            for m in panel_langs:
                code = str(m["code"])
                ckpt_path = ckpt_dir / f"{code}.json"
                ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if all(a in ckpt["arms"] for a in ("qwen4_35b_raw", "qwen4_35b_shunt_guided")):
                    continue

                ld = lang_data[code]
                corpus = ld["corpus"]
                items = ld["items"]
                plan = lang_plans[code]
                sup_model = lang_sup_models[code]
                lsd = lang_sup_data[code]
                sup_tgt = lsd["sup_tgt"]
                sup_vocab_low = lsd["sup_vocab_low"]
                max_tok_q4 = 768 if str(m["script"]) != "Latin" else 256
                tgt_lang_desc = f"{m['name']} (ISO {code}, {m['script']} script)"

                for arm_name in ("qwen4_35b_raw", "qwen4_35b_shunt_guided"):
                    if arm_name in ckpt["arms"]:
                        continue
                    t_arm0 = time.perf_counter()
                    hyps: list[str] = []
                    raw_outs: list[str] = []
                    toks: list[int] = []
                    errs: list[str] = []
                    actual_model_name = "qwen4-35b-a3b"

                    for idx_v, it in enumerate(items):
                        t_idx = int(it["target_index"])
                        ex_results = [
                            SearchResult(
                                index=eid,
                                line_number=eid + 1,
                                source=corpus.source_lines[eid].strip(),
                                target=corpus.target_lines[eid].strip(),
                                score=1.0,
                                coverage=0.0,
                            )
                            for eid in it["example_indices"]
                        ]
                        sys_msg, usr_msg = translation_messages(
                            corpus=corpus,
                            target_index=t_idx,
                            examples=ex_results,
                            source_language="English",
                            target_language=tgt_lang_desc,
                        )
                        msgs = [
                            {"role": sys_msg.role, "content": sys_msg.content},
                            {"role": usr_msg.role, "content": usr_msg.content},
                        ]
                        if arm_name == "qwen4_35b_shunt_guided":
                            locks = plan.per_verse_term_locks[idx_v][:10]
                            dwords = plan.per_verse_picked_words[idx_v][:18]
                            gl = (
                                "[Book glossary]: " + ", ".join(f"{s}={t}" for s, t in locks)
                                if locks
                                else ""
                            )
                            dl = "[Draft vocabulary]: " + " ".join(dwords) if dwords else ""
                            msgs = _inject_shunt_into_ebible_messages(msgs, gl, dl)

                        try:
                            res = _call_llama_server(
                                args.llama_url,
                                msgs,
                                max_tokens=max_tok_q4,
                                temperature=0.0,
                                enable_thinking=False,
                            )
                            if res["actual_model"]:
                                actual_model_name = res["actual_model"]
                            truncated = res["finish_reason"] == "length"
                            hyp = "" if truncated else parse_tagged_output(res["text"], "translation")
                            err = (
                                "Truncated output at completion limit"
                                if truncated
                                else ("" if hyp.strip() else "Empty output")
                            )
                            hyps.append(hyp)
                            raw_outs.append(res["text"])
                            toks.append(res["completion_tokens"])
                            errs.append(err)
                        except Exception as exc:
                            hyps.append("")
                            raw_outs.append("")
                            toks.append(0)
                            errs.append(str(exc))

                    wall_s = time.perf_counter() - t_arm0
                    summ, rows = _score_verse_list(
                        code=code,
                        arm=arm_name,
                        model_label=actual_model_name,
                        meta=m,
                        items=items,
                        hyps=hyps,
                        raw_outputs=raw_outs,
                        sup_vocab_low=sup_vocab_low,
                        sup_tgt=sup_tgt,
                        support_model=sup_model,
                        scorer=scorer,
                        wall_sec=wall_s,
                        completion_tokens_list=toks,
                        errors_list=errs,
                    )
                    ckpt["arms"][arm_name] = summ
                    ckpt["rows"][arm_name] = rows
                    print(
                        f"[{arm_name}][{code}] chrF++={summ['chrf']:.2f} "
                        f"TermCons={summ['term_cons']:.3f} OOV={summ['oov_word_pct']:.1f}% "
                        f"fail={summ['failures']} wall={wall_s:.1f}s",
                        flush=True,
                    )
                    ckpt_path.write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")

    # Step D: Aggregate across all completed languages in ckpt_dir
    lang_summaries: dict[str, dict[str, dict[str, Any]]] = {}
    adaptive_decisions: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    completed_codes: list[str] = []

    for m in panel_langs:
        code = str(m["code"])
        ckpt_path = ckpt_dir / f"{code}.json"
        if not ckpt_path.exists():
            continue
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        completed_codes.append(code)
        lang_summaries[code] = ck["arms"]
        if "adaptive_decision" in ck:
            adaptive_decisions[code] = ck["adaptive_decision"]
        for arm_name, rows in ck["rows"].items():
            all_rows.extend(rows)

    sparse_codes = [str(m["code"]) for m in panel_langs if m["role"] == "sparse" and m["code"] in lang_summaries]
    high_codes = [str(m["code"]) for m in panel_langs if m["role"] == "high" and m["code"] in lang_summaries]
    scripts_map: dict[str, list[str]] = collections.defaultdict(list)
    for m in panel_langs:
        if m["code"] in lang_summaries:
            scripts_map[str(m["script"])].append(str(m["code"]))

    all_arms = sorted({a for d in lang_summaries.values() for a in d})

    overall_18 = {a: _aggregate_subset(lang_summaries, completed_codes, a) for a in all_arms}
    sparse_15 = {a: _aggregate_subset(lang_summaries, sparse_codes, a) for a in all_arms}
    high_3 = {a: _aggregate_subset(lang_summaries, high_codes, a) for a in all_arms}
    by_script = {
        sc: {a: _aggregate_subset(lang_summaries, codes, a) for a in all_arms}
        for sc, codes in sorted(scripts_map.items())
    }

    # Router oracle audit (1.5B H1 vs H2)
    router_hits = 0
    router_total = 0
    router_regret: list[float] = []
    for code in completed_codes:
        arms_c = lang_summaries[code]
        if all(a in arms_c for a in ("H1_1.5B", "H2_1.5B", "H3_adaptive_v5_1.5B")):
            router_total += 1
            h1_c = arms_c["H1_1.5B"]["chrf"]
            h2_c = arms_c["H2_1.5B"]["chrf"]
            ha_c = arms_c["H3_adaptive_v5_1.5B"]["chrf"]
            oracle_c = max(h1_c, h2_c)
            if ha_c >= oracle_c - 1e-6:
                router_hits += 1
            router_regret.append(oracle_c - ha_c)

    # Hierarchical paired bootstrap comparisons across all completed languages
    contrasts = []
    for tr, bl in [
        ("H3_adaptive_v5_1.5B", "A_M3a_1.5B"),
        ("H3_adaptive_v5_1.5B", "H1_1.5B"),
        ("H3_adaptive_v5_1.5B", "H2_1.5B"),
        ("H3_adaptive_v5_1.5B", "B_pure"),
        ("H3_epistemic_1.5B", "A_M3a_1.5B"),
        ("H3_epistemic_1.5B", "H3_adaptive_v5_1.5B"),
        ("H3_adaptive_v5_4B", "A_M3a_4B"),
        ("H3_adaptive_v5_4B", "H3_adaptive_v5_1.5B"),
        ("H3_adaptive_v5_4B", "B_pure"),
        ("H3_epistemic_4B", "A_M3a_4B"),
        ("H3_epistemic_4B", "H3_adaptive_v5_4B"),
        ("qwen4_35b_shunt_guided", "qwen4_35b_raw"),
        ("H3_adaptive_v5_1.5B", "qwen4_35b_raw"),
        ("B_pure", "qwen4_35b_raw"),
    ]:
        if tr in all_arms and bl in all_arms:
            contrasts.append(_hierarchical_paired_bootstrap(all_rows, tr, bl))

    contrasts_sparse = []
    sparse_rows = [r for r in all_rows if r["metadata"]["role"] == "sparse"]
    for tr, bl in [
        ("H3_adaptive_v5_1.5B", "A_M3a_1.5B"),
        ("H3_adaptive_v5_1.5B", "B_pure"),
        ("H3_epistemic_1.5B", "A_M3a_1.5B"),
        ("H3_adaptive_v5_4B", "A_M3a_4B"),
        ("H3_adaptive_v5_4B", "H3_adaptive_v5_1.5B"),
        ("H3_epistemic_4B", "A_M3a_4B"),
        ("qwen4_35b_shunt_guided", "qwen4_35b_raw"),
        ("H3_adaptive_v5_1.5B", "qwen4_35b_raw"),
        ("B_pure", "qwen4_35b_raw"),
    ]:
        if tr in all_arms and bl in all_arms:
            contrasts_sparse.append(_hierarchical_paired_bootstrap(sparse_rows, tr, bl))

    out_payload = {
        "benchmark": "ebible-benchmark-factory/panels/english-nt-complete-v1",
        "book": "PHM",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "completed_languages": completed_codes,
        "sparse_languages": sparse_codes,
        "high_languages": high_codes,
        "overall_18": overall_18,
        "sparse_15": sparse_15,
        "high_3": high_3,
        "by_script": by_script,
        "adaptive_decisions": adaptive_decisions,
        "router_audit": {
            "hits": router_hits,
            "total": router_total,
            "mean_oracle_regret_chrf": round(float(np.mean(router_regret)), 4)
            if router_regret
            else 0.0,
        },
        "contrasts_all": contrasts,
        "contrasts_sparse": contrasts_sparse,
        "per_lang": lang_summaries,
        "split_stats": {
            c: {
                "n_heldout": lang_data[c]["n_heldout"],
                "n_support": lang_data[c]["n_support"],
                "excluded_source_equiv": lang_data[c]["excluded_source_equiv"],
            }
            for c in completed_codes
        },
    }

    res_path = args.out_dir / "track2_results.json"
    res_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    trials_path = args.out_dir / "track2_trials.jsonl"
    trials_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n",
        encoding="utf-8",
    )

    print("\n=== TRACK 2 OVERALL (18-lang PHM) ===", flush=True)
    for arm in sorted(overall_18, key=lambda a: -overall_18[a].get("chrf", 0.0)):
        s = overall_18[arm]
        print(
            f"  {arm:24s} chrF++={s.get('chrf',0):6.2f} BLEU={s.get('bleu',0):5.2f} "
            f"TermCons={s.get('term_cons',0):.3f} OOV={s.get('oov_word_pct',0):5.1f}% "
            f"fail={s.get('total_failures',0)} tok/s={s.get('decode_tok_per_sec', s.get('tok_per_sec',0))}",
            flush=True,
        )
    print(f"Saved: {res_path}", flush=True)


if __name__ == "__main__":
    main()
