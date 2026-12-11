#!/usr/bin/env python3
"""Track 1: eBible Benchmark Factory 8-Language Frozen Panel Head-to-Head (Iter 5).

Evaluates Slipstream (Stack B 1.8M, Stack A M3a 1.5B, Iter 5 H3_adaptive_v5 1.5B,
H3_epistemic 1.5B, and live local Qwen4-35B-A3B raw vs Stack B-guided) on the
exact frozen 8-language sparse panel from ``ebible-benchmark-factory``:

  benchmarks/low-resource-panel/
    - 8 FLORES-absent languages (aii, lif, gaq, usa, mpj, kgk, tzo, wbi)
    - 600 frozen approved_indices per language (zero leakage)
    - 24 primary k=10 held-out units + 16 anchor k=0,3 units (40 total)

Compares directly on identical unit_ids and identical TranslationScorer metrics
against the 7 stored frontier models:
  Claude Fable 5, Claude Opus 4.8, GPT-5.6 Terra, GPT-5.6 Luna,
  Kimi K3, Claude Sonnet 4.6, Qwen 3.5 9B.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import sys
import time
import urllib.error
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

from constrained_translation.prompt_builder import PromptBuilder
from constrained_translation.protocol import AlignedExample, TranslationRequest
from constrained_translation.fast_macro_decoder import FastBatchedMacroDecoder
from constrained_translation.macro_speculator import MacroUnitIndex, _surface_words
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
from scripts.constrained_translation.run_hybrid_fast_benchmark import (
    MODEL_PRESETS,
    _bounded_support_jaccard,
)


def _import_ebiblebench(factory_dir: Path):
    src_dir = factory_dir / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from ebiblebench.metrics import TranslationScorer
    from ebiblebench.prompts import has_tagged_output, parse_tagged_output
    from ebiblebench.sampling import stable_seed

    return TranslationScorer, has_tagged_output, parse_tagged_output, stable_seed


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _pick_safe_batch_size(device: str, requested: int = 0) -> int:
    if requested > 0:
        return int(requested)
    if not str(device).startswith("cuda"):
        return 4
    try:
        import torch

        dev_idx = int(str(device).split(":")[1]) if ":" in str(device) else 0
        free_bytes, _total_bytes = torch.cuda.mem_get_info(dev_idx)
        free_gib = free_bytes / (1024**3)
        if free_gib < 4.2:
            raise RuntimeError(
                f"Insufficient free VRAM on {device}: {free_gib:.2f} GiB (< 4.2 GiB). "
                "Do not disturb live services."
            )
        if free_gib < 8.0:
            return 3
        if free_gib < 14.0:
            return 12
        return 24
    except RuntimeError:
        raise
    except Exception:
        return 3


def _decode_with_oom_fallback(
    decoder: FastBatchedMacroDecoder,
    prompts: Sequence[str],
    indices: Sequence[MacroUnitIndex],
    *,
    mode: str,
    max_tokens: int,
    retrieved_examples_per_verse: Sequence[Sequence[str]],
    batch_size: int,
):
    import torch

    bs = max(1, int(batch_size))
    while True:
        try:
            return decoder.decode_batch(
                prompts,
                indices,
                mode=mode,
                max_tokens=max_tokens,
                retrieved_examples_per_verse=retrieved_examples_per_verse,
                batch_size=bs,
            )
        except torch.OutOfMemoryError:
            decoder._compiled_cache.clear()
            gc.collect()
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"[OOM-fallback] Retrying decode_batch with batch_size={bs}", flush=True)


def _call_llama_server(
    url: str,
    messages: Sequence[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    timeout: float = 120.0,
) -> dict[str, Any]:
    payload = {
        "model": "qwen4-35b-a3b",
        "messages": list(messages),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    backoffs = (3.0, 6.0, 12.0)
    t0 = time.perf_counter()
    raw = None
    for attempt in range(len(backoffs) + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt >= len(backoffs):
                raise
            time.sleep(backoffs[attempt])
    assert raw is not None
    wall_s = time.perf_counter() - t0
    choice = raw["choices"][0]
    usage = raw.get("usage") or {}
    timings = raw.get("timings") or {}
    return {
        "text": (choice["message"].get("content") or "").strip(),
        "finish_reason": str(choice.get("finish_reason") or ""),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "wall_s": wall_s,
        "predicted_per_second": float(timings.get("predicted_per_second") or 0.0),
        "actual_model": str(raw.get("model") or ""),
    }


def _inject_shunt_into_ebible_messages(
    messages: Sequence[dict[str, str]],
    glossary_line: str,
    draft_line: str,
) -> list[dict[str, str]]:
    """Inject Stack B lexical hints cleanly before the final source verse in ebiblebench messages."""
    aids: list[str] = []
    if glossary_line:
        aids.append(glossary_line)
    if draft_line:
        aids.append(draft_line)
    if not aids:
        return [dict(m) for m in messages]
    aid_block = (
        "Relevant lexical aids from approved corpus & Stack B draft "
        "(use when helpful, preserve target idioms):\n" + "\n".join(aids)
    )
    out = [dict(m) for m in messages]
    last_user = out[-1]["content"]
    marker = "Translate this next source verse:"
    if marker in last_user:
        head, tail = last_user.rsplit(marker, 1)
        head = head.rstrip()
        if head:
            out[-1]["content"] = f"{head}\n\n{aid_block}\n\n{marker}{tail}"
        else:
            out[-1]["content"] = f"{aid_block}\n\n{marker}{tail}"
    else:
        out[-1]["content"] = f"{last_user.rstrip()}\n\n{aid_block}"
    return out


def _summarize_arm_equal_lang(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_lang: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_lang[str(r["metadata"]["language_code"])].append(r)
    langs = sorted(by_lang)

    def _lang_mean(key: str) -> float:
        vals = [
            float(np.mean([float(x["metrics"][key]) for x in by_lang[lg]]))
            for lg in langs
        ]
        return float(np.mean(vals))

    oov_vals = [
        float(np.mean([float(x["metrics"].get("oov_word_pct", 0.0)) for x in by_lang[lg]]))
        for lg in langs
    ]
    failures = sum(
        1
        for r in rows
        if (r.get("completion", {}).get("error") or "")
        or not (r.get("translated_text") or "").strip()
    )
    total_wall = sum(float(r.get("wall_sec", 0.0)) for r in rows)
    total_tok = sum(int(r.get("completion", {}).get("completion_tokens", 0)) for r in rows)
    per_lang = {}
    for lg in langs:
        xs = by_lang[lg]
        per_lang[lg] = {
            "n": len(xs),
            "chrf": round(float(np.mean([float(x["metrics"]["chrf"]) for x in xs])), 3),
            "bleu": round(float(np.mean([float(x["metrics"]["bleu"]) for x in xs])), 3),
            "ter": round(float(np.mean([float(x["metrics"]["ter"]) for x in xs])), 3),
            "capped_word_edits": round(
                float(np.mean([float(x["metrics"]["capped_word_edits"]) for x in xs])), 3
            ),
            "oov_word_pct": round(
                float(np.mean([float(x["metrics"].get("oov_word_pct", 0.0)) for x in xs])), 3
            ),
        }

    return {
        "n_rows": len(rows),
        "n_languages": len(langs),
        "equal_lang_chrf": round(_lang_mean("chrf"), 4),
        "equal_lang_bleu": round(_lang_mean("bleu"), 4),
        "equal_lang_ter": round(_lang_mean("ter"), 4),
        "equal_lang_capped_word_edits": round(_lang_mean("capped_word_edits"), 4),
        "equal_lang_oov_word_pct": round(float(np.mean(oov_vals)), 3),
        "raw_mean_chrf": round(float(np.mean([float(r["metrics"]["chrf"]) for r in rows])), 4),
        "failures": int(failures),
        "total_wall_sec": round(total_wall, 3),
        "total_completion_tokens": int(total_tok),
        "per_lang": per_lang,
    }


def _hierarchical_paired_bootstrap(
    rows: Sequence[dict[str, Any]],
    treatment: str,
    baseline: str,
    *,
    metric: str = "chrf",
    samples: int = 20_000,
    seed: int = 20261210,
    practical_margin: float = 2.0,
) -> dict[str, Any]:
    by_arm: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for row in rows:
        by_arm[str(row["arm"])][str(row["unit_id"])] = row
    common = sorted(set(by_arm[treatment]).intersection(by_arm[baseline]))
    if not common:
        return {"error": f"No common units between {treatment} and {baseline}"}
    by_lang: dict[str, list[float]] = collections.defaultdict(list)
    for uid in common:
        tr = by_arm[treatment][uid]
        bl = by_arm[baseline][uid]
        lg = str(tr["metadata"]["language_code"])
        by_lang[lg].append(float(tr["metrics"][metric]) - float(bl["metrics"][metric]))
    langs = sorted(by_lang)
    lang_means = [float(np.mean(by_lang[lg])) for lg in langs]
    rng = np.random.default_rng(seed)
    boot = np.empty(samples, dtype=float)
    n_l = len(langs)
    for i in range(samples):
        sel_l = rng.integers(0, n_l, n_l)
        vals = []
        for idx_l in sel_l:
            arr = np.asarray(by_lang[langs[idx_l]], dtype=float)
            sampled = rng.choice(arr, len(arr), replace=True)
            vals.append(float(np.mean(sampled)))
        boot[i] = float(np.mean(vals))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    tail = min(int(np.sum(boot <= 0)), int(np.sum(boot >= 0)))
    sd = float(np.std(lang_means, ddof=1)) if n_l > 1 else 0.0
    return {
        "treatment": treatment,
        "baseline": baseline,
        "metric": metric,
        "languages": n_l,
        "paired_verses": len(common),
        "mean_difference": round(float(np.mean(lang_means)), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "bootstrap_two_sided_p": round(min(1.0, 2.0 * (tail + 1) / (samples + 1)), 6),
        "prob_leq_zero": round(float(np.mean(boot <= 0)), 4),
        "prob_within_2chrf": round(float(np.mean(np.abs(boot) < practical_margin)), 4),
        "language_mean_diffs": {lg: round(v, 3) for lg, v in zip(langs, lang_means)},
    }


def _compute_oov_pct(hyp: str, support_vocab_lower: set[str]) -> float:
    words = _surface_words(hyp)
    if not words:
        return 0.0
    oov = sum(1 for w in words if w.lower() not in support_vocab_lower)
    return 100.0 * oov / float(len(words))


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1: eBible Factory 8-Lang Panel")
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
    parser.add_argument("--skip-qwen4", action="store_true")
    parser.add_argument("--skip-hf", action="store_true")
    args = parser.parse_args()

    TranslationScorer, has_tagged_output, parse_tagged_output, stable_seed = _import_ebiblebench(
        args.factory_dir
    )
    scorer = TranslationScorer()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    support_cache_dir = args.out_dir / "support_cache_track1"
    support_cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load frozen approved & evaluation indices (zero-leakage assertion)
    panel_dir = args.factory_dir / "benchmarks" / "low-resource-panel"
    approved_indices: list[int] = json.loads(
        (panel_dir / "data" / "approved_indices.json").read_text(encoding="utf-8")
    )
    evaluation_indices: list[int] = json.loads(
        (panel_dir / "data" / "evaluation_indices.json").read_text(encoding="utf-8")
    )
    app_set = set(int(i) for i in approved_indices)
    eval_set = set(int(i) for i in evaluation_indices)
    assert len(approved_indices) == 600
    assert len(evaluation_indices) == 24
    assert app_set.isdisjoint(eval_set), "LEAKAGE ERROR: approved and eval indices overlap!"

    # 2. Load the 7 stored frontier baseline arms
    stored_paths = [
        args.factory_dir / "benchmark_results/low-resource-panel/20260720T213551Z-5d4f3fd1/trials.jsonl",
        args.factory_dir / "benchmark_results/low-resource-panel-frontier/20260721T024042Z-12ad0847/trials.jsonl",
        args.factory_dir / "benchmark_results/low-resource-panel-luna/20260721T030758Z-d4408a86/trials.jsonl",
    ]
    all_rows: list[dict[str, Any]] = []
    for sp in stored_paths:
        all_rows.extend(_load_jsonl(sp))

    frontier_arms = sorted({r["arm"] for r in all_rows})
    print(f"[Track 1] Loaded stored frontier arms: {frontier_arms} ({len(all_rows)} rows)", flush=True)

    # Extract canonical 40 trial specs from luna56
    luna_trials = sorted(
        [r for r in all_rows if r["arm"] == "luna56"],
        key=lambda r: str(r["unit_id"]),
    )
    assert len(luna_trials) == 40
    primary_k10_trials = [
        t for t in luna_trials if int(t["metadata"]["retrieved_example_count"]) == 10
    ]
    assert len(primary_k10_trials) == 24
    for t in luna_trials:
        t_idx = int(t["metadata"]["target_index"])
        assert t_idx in eval_set
        assert set(int(x) for x in t["metadata"]["example_indices"]).issubset(app_set)

    # Language metadata map & corpora ( strictly using 600 approved_indices )
    eng_lines = (args.corpus_dir / "eng-engULB.txt").read_text(encoding="utf-8").splitlines()
    vrefs_all = [v.strip() for v in (args.corpus_dir / "vref.txt").read_text(encoding="utf-8").splitlines()]
    lang_target_file: dict[str, Path] = {
        "aii": args.corpus_dir / "aii-aii.txt",
        "lif": args.corpus_dir / "lif-lifNT2.txt",
        "gaq": args.corpus_dir / "gaq-gaq.txt",
        "usa": args.corpus_dir / "usa-usa.txt",
        "mpj": args.corpus_dir / "mpj-mpj.txt",
        "kgk": args.corpus_dir / "kgk-kgkNT.txt",
        "tzo": args.corpus_dir / "tzo-tzoZNT.txt",
        "wbi": args.corpus_dir / "wbi-wbi.txt",
    }

    lang_corpora: dict[str, dict[str, Any]] = {}
    for code, tpath in lang_target_file.items():
        tgt_lines = tpath.read_text(encoding="utf-8").splitlines()
        sup_src = [eng_lines[i].strip() for i in approved_indices]
        sup_tgt = [tgt_lines[i].strip() for i in approved_indices]
        sup_vocab = {w for line in sup_tgt for w in _surface_words(line)}
        sup_vocab_low = {w.lower() for w in sup_vocab}
        lang_corpora[code] = {
            "tgt_lines": tgt_lines,
            "sup_src": sup_src,
            "sup_tgt": sup_tgt,
            "sup_vocab": sup_vocab,
            "sup_vocab_low": sup_vocab_low,
        }

    # Add oov_word_pct to stored frontier rows against identical 600-verse vocab
    for r in all_rows:
        code = str(r["metadata"]["language_code"])
        hyp = r.get("translated_text") or ""
        r["metrics"]["oov_word_pct"] = round(
            _compute_oov_pct(hyp, lang_corpora[code]["sup_vocab_low"]), 3
        )

    # 3. Fit Stack B Iter 3 strictly on the 600 approved indices per language & generate B_pure_600 + plans
    planner = ShuntHybridPlanner(
        checkpoint_path=str(args.checkpoint) if args.checkpoint.exists() else None,
        device=args.device,
        tok_mode="sfl_skippheme",
        ablate_register=True,
        ablate_rel_bias=True,
        support_cache_dir=str(support_cache_dir),
    )

    lang_plans: dict[str, Any] = {}
    lang_support_models: dict[str, Any] = {}
    lang_primary_trials: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for t in primary_k10_trials:
        lang_primary_trials[str(t["metadata"]["language_code"])].append(t)

    b_pure_timing: dict[str, dict[str, float]] = {}
    for code in sorted(lang_corpora):
        lc = lang_corpora[code]
        p_trials = sorted(
            lang_primary_trials[code],
            key=lambda x: int(x["metadata"]["verse_slot_within_language"]),
        )
        vrefs = [str(t["metadata"]["verse_reference"]) for t in p_trials]
        src_texts = [str(t["source_text"]) for t in p_trials]
        plan, sup_model = planner.plan_book(
            book=f"LRP_{code}",
            vrefs=vrefs,
            src_texts=src_texts,
            support_src=lc["sup_src"],
            support_tgt=lc["sup_tgt"],
        )
        lang_plans[code] = plan
        lang_support_models[code] = sup_model
        b_pure_timing[code] = {
            "support_fit_ms": round(plan.support_fit_ms, 2),
            "shunt_infer_ms": round(plan.shunt_infer_ms, 2),
            "planning_ms": round(plan.planning_ms, 2),
        }

        for idx_v, t in enumerate(p_trials):
            hyp = plan.shunt_clean_drafts[idx_v]
            ref = str(t["reference_text"])
            m = scorer.sentence(hyp, ref)
            m["oov_word_pct"] = round(_compute_oov_pct(hyp, lc["sup_vocab_low"]), 3)
            all_rows.append(
                {
                    "trial_id": f"B_pure_600|{t['unit_id']}",
                    "unit_id": t["unit_id"],
                    "arm": "B_pure_600",
                    "model": "shunt_diffusion/cumulative_iter3_sfl_ctx",
                    "source_text": t["source_text"],
                    "reference_text": ref,
                    "translated_text": hyp,
                    "raw_output": plan.shunt_annot_drafts[idx_v],
                    "metrics": m,
                    "metadata": dict(t["metadata"]),
                    "wall_sec": (plan.planning_ms / 1000.0) / max(1, len(p_trials)),
                    "completion": {
                        "completion_tokens": len(_surface_words(hyp)),
                        "error": "" if hyp.strip() else "Empty output",
                    },
                }
            )
    b_chrf = _summarize_arm_equal_lang([r for r in all_rows if r["arm"] == "B_pure_600"])["equal_lang_chrf"]
    print(f"[Track 1][B_pure_600] equal-lang chrF++ = {b_chrf:.2f} (N=24, 600-verse pool)", flush=True)

    # Map (language_code, target_index) -> verse_idx in lang_plans[code]
    slot_lookup: dict[tuple[str, int], int] = {}
    for code, p_trials in lang_primary_trials.items():
        p_sorted = sorted(
            p_trials, key=lambda x: int(x["metadata"]["verse_slot_within_language"])
        )
        for idx_v, t in enumerate(p_sorted):
            slot_lookup[(code, int(t["metadata"]["target_index"]))] = idx_v

    # 4. Run live local Qwen4-35B-A3B via llama-server:5801 (both raw & Shunt-guided) on ALL 40 trials
    if not args.skip_qwen4:
        for arm_name in ("qwen4_35b_raw", "qwen4_35b_shunt_guided"):
            t_arm0 = time.perf_counter()
            ok_cnt = 0
            trunc_cnt = 0
            err_cnt = 0
            for t in luna_trials:
                code = str(t["metadata"]["language_code"])
                t_idx = int(t["metadata"]["target_index"])
                max_tok = int(t.get("max_tokens", 256))
                ref = str(t["reference_text"])
                msgs = [dict(m) for m in t["messages"]]

                if arm_name == "qwen4_35b_shunt_guided":
                    plan = lang_plans[code]
                    v_slot = slot_lookup[(code, t_idx)]
                    locks = plan.per_verse_term_locks[v_slot][:10]
                    draft_words = plan.per_verse_picked_words[v_slot][:18]
                    gloss_line = (
                        "[Book glossary]: " + ", ".join(f"{sw}={tw}" for sw, tw in locks)
                        if locks
                        else ""
                    )
                    draft_line = (
                        "[Draft vocabulary]: " + " ".join(draft_words) if draft_words else ""
                    )
                    msgs = _inject_shunt_into_ebible_messages(msgs, gloss_line, draft_line)

                try:
                    res = _call_llama_server(
                        args.llama_url,
                        msgs,
                        max_tokens=max_tok,
                        temperature=0.0,
                        enable_thinking=False,
                    )
                    raw_text = res["text"]
                    truncated = res["finish_reason"] == "length"
                    if truncated:
                        trunc_cnt += 1
                    hyp = "" if truncated else parse_tagged_output(raw_text, "translation")
                    err = "Truncated output at completion limit" if truncated else ("" if hyp.strip() else "Empty output")
                    if not err:
                        ok_cnt += 1
                    else:
                        err_cnt += 1
                    m = scorer.sentence(hyp, ref)
                    m["oov_word_pct"] = round(
                        _compute_oov_pct(hyp, lang_corpora[code]["sup_vocab_low"]), 3
                    )
                    all_rows.append(
                        {
                            "trial_id": f"{arm_name}|{t['unit_id']}",
                            "unit_id": t["unit_id"],
                            "arm": arm_name,
                            "model": res["actual_model"] or "qwen4-35b-a3b",
                            "source_text": t["source_text"],
                            "reference_text": ref,
                            "translated_text": hyp,
                            "raw_output": raw_text,
                            "metrics": m,
                            "metadata": dict(t["metadata"]),
                            "wall_sec": res["wall_s"],
                            "completion": {
                                "prompt_tokens": res["prompt_tokens"],
                                "completion_tokens": res["completion_tokens"],
                                "predicted_per_second": res["predicted_per_second"],
                                "finish_reason": res["finish_reason"],
                                "error": err,
                            },
                        }
                    )
                except Exception as exc:
                    err_cnt += 1
                    m = scorer.sentence("", ref)
                    m["oov_word_pct"] = 0.0
                    all_rows.append(
                        {
                            "trial_id": f"{arm_name}|{t['unit_id']}",
                            "unit_id": t["unit_id"],
                            "arm": arm_name,
                            "model": "qwen4-35b-a3b",
                            "source_text": t["source_text"],
                            "reference_text": ref,
                            "translated_text": "",
                            "raw_output": "",
                            "metrics": m,
                            "metadata": dict(t["metadata"]),
                            "wall_sec": 0.0,
                            "completion": {"completion_tokens": 0, "error": str(exc)},
                        }
                    )
            arm_rows_40 = [r for r in all_rows if r["arm"] == arm_name]
            arm_rows_24 = [
                r for r in arm_rows_40 if int(r["metadata"]["retrieved_example_count"]) == 10
            ]
            s40 = _summarize_arm_equal_lang(arm_rows_40)
            s24 = _summarize_arm_equal_lang(arm_rows_24)
            print(
                f"[Track 1][{arm_name}] all40 chrF++={s40['equal_lang_chrf']:.2f} | "
                f"k=10 chrF++={s24['equal_lang_chrf']:.2f} | ok={ok_cnt} trunc={trunc_cnt} err={err_cnt} "
                f"wall={time.perf_counter()-t_arm0:.1f}s",
                flush=True,
            )

    # 5. Run HF local models (Qwen2.5-1.5B + Qwen3-4B) constrained Stack A & Iter 5 Hybrid arms (k=10, N=24)
    adaptive_decisions: dict[str, dict[str, dict[str, Any]]] = {}
    epistemic_by_lang: dict[str, dict[str, dict[str, Any]]] = {}
    if not args.skip_hf:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_specs = [m.strip() for m in args.models.split(",") if m.strip()]
        prompt_builder = PromptBuilder()

        for m_spec in model_specs:
            bs_base = _pick_safe_batch_size(args.device, args.batch_size)
            m_path = MODEL_PRESETS.get(m_spec, m_spec)
            print(f"\n[Track 1][HF] Loading {m_spec} ({m_path})...", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(m_path, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                m_path, dtype=torch.bfloat16, local_files_only=True
            ).to(args.device)
            model.eval()
            model_num_params = sum(p.numel() for p in model.parameters())
            tag = "4B" if model_num_params > 2_500_000_000 else "1.5B"
            bs_safe = min(9, bs_base) if model_num_params > 2_500_000_000 else bs_base
            print(
                f"[Track 1][{tag}] {model_num_params/1e9:.2f}B params, micro_batch_size={bs_safe}",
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
            adaptive_decisions[tag] = {}
            epistemic_by_lang[tag] = {}

            for code in sorted(lang_corpora):
                lc = lang_corpora[code]
                sup_tgt = lc["sup_tgt"]
                plan = lang_plans[code]
                p_trials = sorted(
                    lang_primary_trials[code],
                    key=lambda x: int(x["metadata"]["verse_slot_within_language"]),
                )
                tgt_lines = lc["tgt_lines"]

                fertility = compute_script_bpe_fertility(sup_tgt, tokenizer)
                chosen_mode = select_adaptive_hybrid_mode(fertility, model_num_params)
                adaptive_decisions[tag][code] = {
                    "script_bpe_fertility": round(fertility, 3),
                    "chosen_mode": chosen_mode,
                }

                ex_tgts_all: list[list[str]] = []
                base_prompts: list[str] = []
                guided_prompts: list[str] = []
                ep_prompts: list[str] = []
                for idx_v, t in enumerate(p_trials):
                    ex_ids = [int(i) for i in t["metadata"]["example_indices"]]
                    exs = tuple(
                        AlignedExample(
                            verse_idx=int(eid),
                            source=eng_lines[eid].strip(),
                            target=tgt_lines[eid].strip(),
                            selection_score=1.0,
                            selection_method="semantic",
                            evidence_tier=1,
                        )
                        for eid in ex_ids
                    )
                    ex_tgts_all.append([e.target for e in exs])
                    req = TranslationRequest(
                        item_id=str(t["unit_id"]),
                        source_text=str(t["source_text"]),
                        semantic_examples=exs,
                        coverage_examples=(),
                        attested_vocab=frozenset(lc["sup_vocab"]),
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
                    min_corpus_ngram_freq=2,
                    use_sfl_skipgrams=True,
                    extra_stop_ids=extra_stop_ids,
                    extra_words=batch_ret_words,
                )
                indices_6k = [
                    base_6k.with_retrieved_examples(ex_tgts_all[v], tokenizer)
                    for v in range(len(p_trials))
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
                    for v in range(len(p_trials))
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
                    for v in range(len(p_trials))
                ]

                arm_configs = [
                    (f"A_M3a_{tag}_600", base_prompts, indices_6k),
                    (f"H1_{tag}_600", base_prompts, indices_pruned),
                    (f"H2_{tag}_600", guided_prompts, indices_pruned),
                    (f"H3_epistemic_{tag}_600", ep_prompts, indices_epistemic),
                ]
                rows_by_subarm: dict[str, list[dict[str, Any]]] = {}
                for arm_name, a_prompts, a_indices in arm_configs:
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
                    if arm_name.startswith("H3_epistemic"):
                        ep_stat = compute_surface_epistemic_metrics(
                            [str(t["source_text"]) for t in p_trials],
                            raw_hyps,
                            [str(t["reference_text"]) for t in p_trials],
                            lang_support_models[code],
                            support_surface_vocab=lc["sup_vocab"],
                        )
                        hyps_scored = ep_stat.pop("clean_hyp_texts")
                        epistemic_by_lang[tag][code] = ep_stat

                    arm_rows: list[dict[str, Any]] = []
                    for idx_v, t in enumerate(p_trials):
                        hyp = hyps_scored[idx_v]
                        ref = str(t["reference_text"])
                        m = scorer.sentence(hyp, ref)
                        m["oov_word_pct"] = round(_compute_oov_pct(hyp, lc["sup_vocab_low"]), 3)
                        row_obj = {
                            "trial_id": f"{arm_name}|{t['unit_id']}",
                            "unit_id": t["unit_id"],
                            "arm": arm_name,
                            "model": m_spec,
                            "source_text": t["source_text"],
                            "reference_text": ref,
                            "translated_text": hyp,
                            "raw_output": raw_hyps[idx_v],
                            "metrics": m,
                            "metadata": dict(t["metadata"]),
                            "wall_sec": bres.wall_time_s / max(1, len(p_trials)),
                            "completion": {
                                "completion_tokens": bres.results[idx_v].tokens_generated,
                                "decode_tok_per_sec": round(dec_tok_s, 1),
                                "error": "" if hyp.strip() else "Empty output",
                            },
                        }
                        arm_rows.append(row_obj)
                        all_rows.append(row_obj)
                    rows_by_subarm[arm_name] = arm_rows

                # Deterministic H3_adaptive_v5 derived from H1 or H2
                src_subarm = f"{chosen_mode}_{tag}_600"
                adapt_name = f"H3_adaptive_v5_{tag}_600"
                for r in rows_by_subarm[src_subarm]:
                    rc = dict(r)
                    rc["arm"] = adapt_name
                    rc["trial_id"] = f"{adapt_name}|{r['unit_id']}"
                    all_rows.append(rc)

                decoder._compiled_cache.clear()
                gc.collect()
                if str(args.device).startswith("cuda"):
                    torch.cuda.empty_cache()

            del decoder, model, tokenizer
            gc.collect()
            if str(args.device).startswith("cuda"):
                torch.cuda.empty_cache()

    # 6. Build exact comparisons on BOTH k=10 (N=24 primary) and 0/3/10 (N=40 all)
    all_arm_names = sorted({r["arm"] for r in all_rows})
    rows_k10 = [
        r for r in all_rows if int(r["metadata"]["retrieved_example_count"]) == 10
    ]
    k10_summary = {
        arm: _summarize_arm_equal_lang([r for r in rows_k10 if r["arm"] == arm])
        for arm in all_arm_names
    }

    arms_40 = [
        arm
        for arm in all_arm_names
        if sum(1 for r in all_rows if r["arm"] == arm) == 40
    ]
    all40_summary = {
        arm: _summarize_arm_equal_lang([r for r in all_rows if r["arm"] == arm])
        for arm in arms_40
    }

    contrasts_k10 = []
    pairs_k10 = [
        ("qwen4_35b_raw", "fable"),
        ("qwen4_35b_raw", "opus48"),
        ("qwen4_35b_raw", "luna56"),
        ("qwen4_35b_raw", "sonnet"),
        ("qwen4_35b_raw", "qwen"),
        ("qwen4_35b_shunt_guided", "qwen4_35b_raw"),
        ("qwen4_35b_shunt_guided", "fable"),
        ("qwen4_35b_shunt_guided", "opus48"),
        ("qwen4_35b_shunt_guided", "luna56"),
        ("qwen4_35b_shunt_guided", "qwen"),
        ("H3_adaptive_v5_1.5B_600", "A_M3a_1.5B_600"),
        ("H3_adaptive_v5_1.5B_600", "B_pure_600"),
        ("H3_adaptive_v5_1.5B_600", "qwen"),
        ("H3_adaptive_v5_1.5B_600", "sonnet"),
        ("H3_adaptive_v5_1.5B_600", "kimi_k3"),
        ("H3_adaptive_v5_1.5B_600", "luna56"),
        ("B_pure_600", "qwen"),
        ("B_pure_600", "sonnet"),
    ]
    present_k10 = set(k10_summary)
    for tr, bl in pairs_k10:
        if tr in present_k10 and bl in present_k10:
            contrasts_k10.append(_hierarchical_paired_bootstrap(rows_k10, tr, bl))

    contrasts_all40 = []
    for tr, bl in [
        ("qwen4_35b_raw", "fable"),
        ("qwen4_35b_raw", "luna56"),
        ("qwen4_35b_raw", "qwen"),
        ("qwen4_35b_shunt_guided", "qwen4_35b_raw"),
        ("qwen4_35b_shunt_guided", "fable"),
    ]:
        if tr in arms_40 and bl in arms_40:
            contrasts_all40.append(
                _hierarchical_paired_bootstrap(
                    [r for r in all_rows if r["arm"] in arms_40], tr, bl
                )
            )

    payload = {
        "benchmark": "ebible-benchmark-factory/benchmarks/low-resource-panel",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "approved_pool_size": len(approved_indices),
        "primary_k10_units": len(primary_k10_trials),
        "all_condition_units": len(luna_trials),
        "adaptive_decisions": adaptive_decisions,
        "b_pure_timing": b_pure_timing,
        "epistemic_by_lang": epistemic_by_lang,
        "k10_summary": k10_summary,
        "all40_summary": all40_summary,
        "contrasts_k10": contrasts_k10,
        "contrasts_all40": contrasts_all40,
    }

    res_path = args.out_dir / "track1_results.json"
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save only newly run local trials cleanly to track1_trials.jsonl
    new_arms = set(all_arm_names) - set(frontier_arms)
    new_rows = [r for r in all_rows if r["arm"] in new_arms]
    trials_path = args.out_dir / "track1_trials.jsonl"
    trials_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in new_rows) + "\n",
        encoding="utf-8",
    )

    print("\n=== TRACK 1 SUMMARY (k=10, 8 langs x 3 = 24 paired verses) ===", flush=True)
    for arm in sorted(k10_summary, key=lambda a: -k10_summary[a]["equal_lang_chrf"]):
        s = k10_summary[arm]
        print(
            f"  {arm:26s} chrF++={s['equal_lang_chrf']:6.2f} BLEU={s['equal_lang_bleu']:5.2f} "
            f"TER={s['equal_lang_ter']:6.2f} OOV={s['equal_lang_oov_word_pct']:5.1f}% fail={s['failures']}",
            flush=True,
        )
    print(f"Saved: {res_path}", flush=True)


if __name__ == "__main__":
    main()
