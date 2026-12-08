#!/usr/bin/env python3
"""Unified Track 1 (llama.cpp / llama-swap) & Track 2 (PyTorch Macro-Speculator)
benchmark runner on hermes-linux using the frozen english-nt-complete-v1 panel.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from constrained_translation.batch_runner import BatchItem, BatchRunner
from constrained_translation.example_selector import ExampleSelector
from constrained_translation.experiment.manifest import _passes_filters
from constrained_translation.llama_cpp_backend import LlamaCppBackend
from constrained_translation.macro_speculator import (
    MacroSpeculativeDecoder,
    MacroUnitIndex,
    _surface_words,
    char_4gram_jaccard,
)
from constrained_translation.prompt_builder import PromptBuilder
from constrained_translation.protocol import TranslationRequest
from constrained_translation.text_normalize import normalize_source_units
from constrained_translation.unk_detector import UNKDetector
from metrics.chrf import chrF_plus_plus

# Frozen 6-language diverse slice from panels/english-nt-complete-v1/selected.json
PANEL_LANGUAGES: dict[str, dict[str, str]] = {
    "spa": {
        "name": "Spanish",
        "role": "high",
        "script": "Latin",
        "family": "Indo-European",
        "target_file": "spa-spabes.txt",
    },
    "aii": {
        "name": "Assyrian Neo-Aramaic",
        "role": "sparse",
        "script": "Syriac",
        "family": "Afro-Asiatic",
        "target_file": "aii-aii.txt",
    },
    "nlx": {
        "name": "Nahali",
        "role": "sparse",
        "script": "Devanagari",
        "family": "Indo-European",
        "target_file": "nlx-nlx.txt",
    },
    "juy": {
        "name": "Juray",
        "role": "sparse",
        "script": "Odia",
        "family": "Austroasiatic",
        "target_file": "juy-juy.txt",
    },
    "sus": {
        "name": "Susu",
        "role": "sparse",
        "script": "Arabic",
        "family": "Mande",
        "target_file": "sus-susa.txt",
    },
    "ttc": {
        "name": "Tektiteko",
        "role": "sparse",
        "script": "Latin",
        "family": "Mayan",
        "target_file": "ttc-ttcNT.txt",
    },
}

DEFAULT_CORPUS_DIR = "/home/clear/frontierrnd/ebible-corpus"
HELD_OUT_BOOKS = ("PHM", "1JN")
NT_BOOKS_SET = {
    "MAT", "MRK", "LUK", "JHN", "ACT", "ROM", "1CO", "2CO", "GAL", "EPH",
    "PHP", "COL", "1TH", "2TH", "1TI", "2TI", "TIT", "PHM", "HEB", "JAS",
    "1PE", "2PE", "1JN", "2JN", "3JN", "JUD", "REV",
}

_UNK_RE = re.compile(r"\[UNK:[^\]]*\]")


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def _word_levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, wb in enumerate(b, start=1):
            curr[j] = prev[j - 1] if wa == wb else 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    return prev[-1]


def _corpus_bleu(hyps: Sequence[str], refs: Sequence[str]) -> float:
    """Corpus BLEU-4 (0..100) with +1 smoothing on higher n-grams."""
    if not hyps:
        return 0.0
    p_logs: list[float] = []
    hyp_len = 0
    ref_len = 0
    for n in range(1, 5):
        matches = 0
        total = 0
        for h, r in zip(hyps, refs):
            hw = _surface_words(h)
            rw = _surface_words(r)
            if n == 1:
                hyp_len += len(hw)
                ref_len += len(rw)
            if len(hw) >= n:
                h_ng = collections.Counter(tuple(hw[i : i + n]) for i in range(len(hw) - n + 1))
                r_ng = collections.Counter(tuple(rw[i : i + n]) for i in range(len(rw) - n + 1))
                matches += sum((h_ng & r_ng).values())
                total += sum(h_ng.values())
        if n == 1:
            if total == 0 or matches == 0:
                return 0.0
            p_logs.append(math.log(matches / total))
        else:
            p_logs.append(math.log((matches + 1.0) / (total + 1.0)))
    if hyp_len == 0:
        return 0.0
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / max(1, hyp_len))
    return 100.0 * bp * math.exp(sum(p_logs) / 4.0)


def _paired_bootstrap_ci(diffs: Sequence[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    if not diffs:
        return [0.0, 0.0]
    arr = np.array(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


# ---------------------------------------------------------------------------
# Zero-leakage split builder
# ---------------------------------------------------------------------------


def prepare_language_split(
    lang: str,
    corpus_dir: Path,
    manifest_root: Path,
    n_per_lang: int,
) -> dict[str, Any]:
    """Build and cache strictly book-disjoint + source-equiv-disjoint split."""
    meta = PANEL_LANGUAGES[lang]
    lang_dir = manifest_root / lang
    lang_dir.mkdir(parents=True, exist_ok=True)
    heldout_path = lang_dir / f"heldout_n{n_per_lang}.jsonl"
    sup_src_path = lang_dir / f"support_src_n{n_per_lang}.txt"
    sup_tgt_path = lang_dir / f"support_tgt_n{n_per_lang}.txt"
    meta_path = lang_dir / f"split_meta_n{n_per_lang}.json"

    if heldout_path.exists() and sup_src_path.exists() and sup_tgt_path.exists() and meta_path.exists():
        items = [json.loads(ln) for ln in heldout_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(items) == n_per_lang:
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

    phm_rows: list[int] = []
    ijn_rows: list[int] = []
    other_nt_rows: list[int] = []

    for i in range(n_rows):
        vref = vrefs[i]
        book = vref.split()[0] if vref else ""
        if book not in NT_BOOKS_SET:
            continue
        ok, _ = _passes_filters(eng_lines[i], tgt_lines[i])
        if not ok:
            continue
        if book == "PHM":
            phm_rows.append(i)
        elif book == "1JN":
            ijn_rows.append(i)
        else:
            other_nt_rows.append(i)

    n_phm = min(len(phm_rows), max(1, n_per_lang // 2))
    n_1jn = min(len(ijn_rows), n_per_lang - n_phm)
    heldout_indices = phm_rows[:n_phm] + ijn_rows[:n_1jn]
    if len(heldout_indices) < n_per_lang:
        # Top up from remaining PHM/1JN if needed
        rem = [idx for idx in phm_rows[n_phm:] + ijn_rows[n_1jn:]]
        heldout_indices.extend(rem[: n_per_lang - len(heldout_indices)])

    heldout_src_seqs = {
        tuple(normalize_source_units(eng_lines[idx])) for idx in heldout_indices
    }

    items = []
    for idx in heldout_indices:
        items.append({
            "item_id": vrefs[idx],
            "corpus_idx": idx,
            "source_text": eng_lines[idx].strip(),
            "target_text": tgt_lines[idx].strip(),
        })

    # Support pool: strictly non-PHM, non-1JN, and no source-equivalence overlap with heldout
    sup_src_lines: list[str] = []
    sup_tgt_lines: list[str] = []
    excluded_equiv = 0
    for idx in other_nt_rows:
        seq = tuple(normalize_source_units(eng_lines[idx]))
        if seq in heldout_src_seqs:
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


# ---------------------------------------------------------------------------
# Scoring an arm's outputs against reference + support pool
# ---------------------------------------------------------------------------


def score_language_arm(
    records: Sequence[dict[str, Any]],
    support_target_texts: Sequence[str],
    wall_sec: float,
    grammar_compile_ms: float = 0.0,
) -> dict[str, Any]:
    support_vocab = {
        w
        for txt in support_target_texts
        for w in _surface_words(txt)
    }

    hyps_all: list[str] = []
    refs_all: list[str] = []
    chrf_scores: list[float] = []
    wer_scores: list[float] = []
    oov_rates: list[float] = []
    max_jaccards: list[float] = []
    unk_counts = 0
    accepted = 0
    hard_fails = 0
    cov_pass = 0
    total_out_tokens = 0
    total_prompt_tokens = 0
    total_cached_tokens = 0
    forward_passes_list: list[int] = []
    tpp_list: list[float] = []
    macro_accepts: collections.Counter[str] = collections.Counter()

    for rec in records:
        ref = rec["reference"]
        hyp = rec.get("translation") or ""
        hard_fail = bool(rec.get("hard_failure", False))
        if rec.get("coverage_pass", True):
            cov_pass += 1
        if hard_fail:
            hard_fails += 1
            eff_hyp = ""
        else:
            accepted += 1
            eff_hyp = hyp

        # Strip [UNK:...] before quality/OOV scoring, while counting UNK usage separately
        unks_found = _UNK_RE.findall(eff_hyp)
        if unks_found:
            unk_counts += 1
        clean_hyp = _UNK_RE.sub(" ", eff_hyp).strip()

        hyps_all.append(clean_hyp)
        refs_all.append(ref)
        chrf_scores.append(100.0 * chrF_plus_plus(clean_hyp, ref) if clean_hyp else 0.0)

        hw = _surface_words(clean_hyp)
        rw = _surface_words(ref)
        if rw:
            wer_scores.append(_word_levenshtein(hw, rw) / len(rw))
        if hw:
            oov_rates.append(sum(1 for w in hw if w not in support_vocab) / len(hw))
        else:
            oov_rates.append(0.0)

        ex_targets = rec.get("example_targets") or []
        if clean_hyp and ex_targets:
            max_jaccards.append(max(char_4gram_jaccard(clean_hyp, et) for et in ex_targets))
        else:
            max_jaccards.append(0.0)

        total_out_tokens += int(rec.get("output_tokens", 0) or 0)
        total_prompt_tokens += int(rec.get("prompt_tokens", 0) or 0)
        total_cached_tokens += int(rec.get("cached_tokens", 0) or 0)
        if "forward_passes" in rec:
            forward_passes_list.append(int(rec["forward_passes"]))
        if "tokens_per_pass" in rec:
            tpp_list.append(float(rec["tokens_per_pass"]))
        for k, v in (rec.get("macro_accepts_by_type") or {}).items():
            macro_accepts[k] += int(v)

    n = max(1, len(records))
    out: dict[str, Any] = {
        "n": len(records),
        "chrf_pp": round(float(np.mean(chrf_scores)), 3),
        "bleu": round(_corpus_bleu(hyps_all, refs_all), 3),
        "word_edit_rate": round(float(np.mean(wer_scores)) if wer_scores else 1.0, 4),
        "strict_accept_pct": round(100.0 * accepted / n, 2),
        "hard_failure_pct": round(100.0 * hard_fails / n, 2),
        "coverage_pass_pct": round(100.0 * cov_pass / n, 2),
        "unk_output_pct": round(100.0 * unk_counts / n, 2),
        "oov_word_pct": round(100.0 * float(np.mean(oov_rates)), 2),
        "mean_max_ex_jaccard": round(float(np.mean(max_jaccards)), 4),
        "max_ex_jaccard": round(float(np.max(max_jaccards)) if max_jaccards else 0.0, 4),
        "wall_sec": round(wall_sec, 3),
        "verses_per_sec": round(len(records) / max(1e-6, wall_sec), 3),
        "effective_tok_per_sec": round(total_out_tokens / max(1e-6, wall_sec), 2),
        "total_output_tokens": total_out_tokens,
        "cache_hit_pct": round(100.0 * total_cached_tokens / max(1, total_prompt_tokens), 2),
        "grammar_compile_ms": round(grammar_compile_ms, 2),
    }
    if forward_passes_list:
        out["mean_forward_passes"] = round(float(np.mean(forward_passes_list)), 2)
        out["mean_tokens_per_pass"] = round(float(np.mean(tpp_list)), 3)
        out["macro_accepts_by_type"] = dict(macro_accepts)
    return out


# ---------------------------------------------------------------------------
# Track 1 runner (LlamaCppBackend + BatchRunner)
# ---------------------------------------------------------------------------


TRACK1_ARMS: dict[str, dict[str, Any]] = {
    "A0_unconstrained": {
        "grammar_mode": "unconstrained",
        "audit_mode": "none",
        "allow_partial_coverage": False,
        "max_retries": 0,
        "allow_unconstrained": True,
        "populate_token_ids": False,
    },
    "A1_legacy_strict": {
        "grammar_mode": "per_item_strict",
        "audit_mode": "strict_id",
        "allow_partial_coverage": False,
        "max_retries": 2,
        "allow_unconstrained": False,
        "populate_token_ids": True,
    },
    "A2_fixed_10verse": {
        "grammar_mode": "per_item_surface",
        "audit_mode": "surface_only",
        "allow_partial_coverage": True,
        "max_retries": 2,
        "allow_unconstrained": False,
        "populate_token_ids": False,
    },
    "A3_support_pool": {
        "grammar_mode": "support_pool",
        "audit_mode": "surface_only",
        "allow_partial_coverage": True,
        "max_retries": 2,
        "allow_unconstrained": False,
        "populate_token_ids": False,
    },
    "A4_sfl_morpheme": {
        "grammar_mode": "sfl_morpheme",
        "audit_mode": "surface_only",
        "allow_partial_coverage": True,
        "max_retries": 2,
        "allow_unconstrained": False,
        "populate_token_ids": False,
    },
}


def run_track1(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_root = Path(args.manifest_dir)
    corpus_dir = Path(args.corpus_dir)

    arm_names = args.arms if args.arms else list(TRACK1_ARMS.keys())
    all_summaries: dict[str, Any] = {
        "track": args.track,
        "model": args.model,
        "base_url": args.base_url,
        "parallel": args.parallel,
        "languages": args.languages,
        "n_per_lang": args.n_per_lang,
        "arms": {},
    }

    splits = {
        lang: prepare_language_split(lang, corpus_dir, manifest_root, args.n_per_lang)
        for lang in args.languages
    }

    for arm_name in arm_names:
        cfg = TRACK1_ARMS[arm_name]
        arm_dir = out_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        per_lang_metrics: dict[str, Any] = {}

        for lang in args.languages:
            split = splits[lang]
            sup_tgt_texts = Path(split["support_tgt_path"]).read_text(encoding="utf-8").splitlines()
            items = [
                BatchItem(item_id=it["item_id"], source_text=it["source_text"], exclude_idx=None)
                for it in split["items"]
            ]
            ref_by_id = {it["item_id"]: it["target_text"] for it in split["items"]}

            class _TimedBackend(LlamaCppBackend):
                def __init__(self, *a, **kw):
                    super().__init__(*a, **kw)
                    self.cached_tokens_by_prompt: dict[str, int] = {}

                def generate(self, prompt, grammar, max_tokens, temperature=0.0):
                    res = super().generate(prompt, grammar, max_tokens, temperature)
                    self.cached_tokens_by_prompt[prompt[:80]] = int(
                        self.last_timings.get("cached_tokens", self.last_timings.get("cache_n", 0)) or 0
                    )
                    return res

            backend = _TimedBackend(
                base_url=args.base_url,
                model=args.model,
                allow_unconstrained=cfg["allow_unconstrained"],
                populate_token_ids=cfg["populate_token_ids"],
                cache_prompt=True,
                disable_thinking=True,
                stop=("\n",),
            )

            log_path = arm_dir / f"{lang}_events.jsonl"
            if log_path.exists():
                log_path.unlink()

            runner = BatchRunner(
                source_file=split["support_src_path"],
                target_file=split["support_tgt_path"],
                backend=backend,
                log_path=str(log_path),
                max_retries=cfg["max_retries"],
                n_semantic=5,
                n_coverage=5,
                max_tokens=args.max_tokens,
                temperature=0.0,
                allow_partial_coverage=cfg["allow_partial_coverage"],
                audit_mode=cfg["audit_mode"],
                grammar_mode=cfg["grammar_mode"],
                support_target_texts=sup_tgt_texts,
                max_workers=args.parallel,
            )

            t0 = time.monotonic()
            results, _ = runner.run(items)
            wall_sec = time.monotonic() - t0

            records: list[dict[str, Any]] = []
            for r in results:
                ex_tgts = [
                    ex.target
                    for ex in (*r.request.semantic_examples, *r.request.coverage_examples)
                ]
                recs_gen = r.generation_result
                rec = {
                    "item_id": r.item_id,
                    "source_text": r.source_text,
                    "reference": ref_by_id[r.item_id],
                    "translation": r.translation,
                    "hard_failure": r.hard_failure,
                    "coverage_pass": r.coverage_pass,
                    "error": r.error,
                    "example_targets": ex_tgts,
                    "output_tokens": recs_gen.output_tokens if recs_gen else 0,
                    "prompt_tokens": recs_gen.prompt_tokens if recs_gen else 0,
                    "cached_tokens": backend.cached_tokens_by_prompt.get(r.request.prompt[:80], 0),
                }
                records.append(rec)

            (arm_dir / f"{lang}_records.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n",
                encoding="utf-8",
            )
            m = score_language_arm(
                records,
                sup_tgt_texts,
                wall_sec=wall_sec,
                grammar_compile_ms=runner.last_base_grammar_ms,
            )
            if runner.last_sfl_stats:
                m["sfl_stats"] = runner.last_sfl_stats
            per_lang_metrics[lang] = m
            print(
                f"[{arm_name}][{lang}] chrF++={m['chrf_pp']:.2f} "
                f"accept={m['strict_accept_pct']:.1f}% oov={m['oov_word_pct']:.1f}% "
                f"v/s={m['verses_per_sec']:.2f} tok/s={m['effective_tok_per_sec']:.1f} "
                f"gram_ms={m['grammar_compile_ms']:.1f}",
                flush=True,
            )

        all_summaries["arms"][arm_name] = _aggregate_arm(per_lang_metrics, args.languages)

    _attach_paired_deltas(all_summaries, baseline_arm="A0_unconstrained", languages=args.languages)
    (out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    return all_summaries


# ---------------------------------------------------------------------------
# Track 2 runner (PyTorch MacroSpeculativeDecoder on GPU)
# ---------------------------------------------------------------------------


TRACK2_ARMS: dict[str, str] = {
    "M0_unconstrained": "unconstrained",
    "M1_trie_token": "trie_token",
    "M2_trie_fast_forward": "trie_fast_forward",
    "M3a_macro_spec_lossless": "macro_spec_lossless",
    "M3b_macro_beam_prob": "macro_beam_prob",
}


def run_track2(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_root = Path(args.manifest_dir)
    corpus_dir = Path(args.corpus_dir)

    print(f"[Track 2] Loading {args.hf_model_dir} onto {args.device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.hf_model_dir)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.hf_model_dir,
            dtype=torch.bfloat16,
        )
    except ValueError:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        model = Qwen3_5ForCausalLM.from_pretrained(
            args.hf_model_dir,
            dtype=torch.bfloat16,
        )
    model = model.to(args.device)
    model.eval()
    decoder = MacroSpeculativeDecoder(model, tokenizer, device=args.device)

    extra_stop_ids: list[int] = []
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if tid is not None and isinstance(tid, int) and tid >= 0:
            extra_stop_ids.append(tid)

    arm_names = args.arms if args.arms else list(TRACK2_ARMS.keys())
    splits = {
        lang: prepare_language_split(lang, corpus_dir, manifest_root, args.n_per_lang)
        for lang in args.languages
    }

    # Precompute retrieval + language MacroUnitIndex ONCE per language (shared across M0..M3b).
    lang_prep: dict[str, dict[str, Any]] = {}
    prompt_builder = PromptBuilder()
    unk_detector = UNKDetector()

    for lang in args.languages:
        split = splits[lang]
        sup_tgt_texts = Path(split["support_tgt_path"]).read_text(encoding="utf-8").splitlines()
        selector = ExampleSelector(
            source_file=split["support_src_path"],
            target_file=split["support_tgt_path"],
            n_semantic=5,
            n_coverage=5,
        )
        t_idx = time.monotonic()
        base_index = MacroUnitIndex.build_language_base(
            sup_tgt_texts,
            tokenizer,
            max_words=6000,
            max_corpus_ngrams=1500,
            min_corpus_ngram_freq=3,
            use_sfl_skipgrams=True,
            extra_stop_ids=extra_stop_ids,
        )
        index_build_ms = (time.monotonic() - t_idx) * 1000.0

        prepared_items = []
        for it in split["items"]:
            examples = selector.select(it["source_text"], exclude_idx=None)
            src_vocab = frozenset(
                u for ex in examples for u in normalize_source_units(ex.source)
            )
            unk_spans = unk_detector.detect(it["source_text"], src_vocab)
            req_plain = TranslationRequest(
                item_id=it["item_id"],
                source_text=it["source_text"],
                semantic_examples=tuple(ex for ex in examples if ex.selection_method == "semantic"),
                coverage_examples=tuple(ex for ex in examples if ex.selection_method == "coverage"),
                attested_vocab=base_index.attested_vocab,
                unk_spans=(),
                grammar_str="",
                prompt="",
            )
            prompt_plain = prompt_builder.build(req_plain)
            ex_tgts = [ex.target for ex in examples]
            item_index = base_index.with_retrieved_examples(ex_tgts, tokenizer)
            prepared_items.append({
                "item_id": it["item_id"],
                "source_text": it["source_text"],
                "reference": it["target_text"],
                "prompt": prompt_plain,
                "example_targets": ex_tgts,
                "unk_spans": unk_spans,
                "index": item_index,
            })

        lang_prep[lang] = {
            "support_tgt_texts": sup_tgt_texts,
            "base_index": base_index,
            "index_build_ms": index_build_ms,
            "prepared_items": prepared_items,
        }

    all_summaries: dict[str, Any] = {
        "track": "2",
        "model": args.hf_model_dir,
        "device": args.device,
        "languages": args.languages,
        "n_per_lang": args.n_per_lang,
        "arms": {},
    }

    for arm_name in arm_names:
        mode = TRACK2_ARMS[arm_name]
        arm_dir = out_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        per_lang_metrics: dict[str, Any] = {}

        for lang in args.languages:
            lp = lang_prep[lang]
            records: list[dict[str, Any]] = []
            t0 = time.monotonic()
            for pit in lp["prepared_items"]:
                res = decoder.decode(
                    pit["prompt"],
                    pit["index"],
                    mode=mode,
                    max_tokens=args.max_tokens,
                    retrieved_target_texts=pit["example_targets"],
                )
                records.append({
                    "item_id": pit["item_id"],
                    "source_text": pit["source_text"],
                    "reference": pit["reference"],
                    "translation": res.text,
                    "hard_failure": False,
                    "coverage_pass": len(pit["unk_spans"]) == 0,
                    "example_targets": pit["example_targets"],
                    "output_tokens": res.tokens_generated,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "forward_passes": res.forward_passes,
                    "tokens_per_pass": res.tokens_per_pass,
                    "macro_accepts_by_type": res.macro_accepts_by_type,
                })
            wall_sec = time.monotonic() - t0
            (arm_dir / f"{lang}_records.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n",
                encoding="utf-8",
            )
            m = score_language_arm(
                records,
                lp["support_tgt_texts"],
                wall_sec=wall_sec,
                grammar_compile_ms=lp["index_build_ms"],
            )
            per_lang_metrics[lang] = m
            print(
                f"[{arm_name}][{lang}] chrF++={m['chrf_pp']:.2f} "
                f"oov={m['oov_word_pct']:.1f}% tok/pass={m.get('mean_tokens_per_pass', 1.0):.2f} "
                f"passes={m.get('mean_forward_passes', 0.0):.1f} "
                f"tok/s={m['effective_tok_per_sec']:.1f} jaccard={m['mean_max_ex_jaccard']:.3f}",
                flush=True,
            )

        all_summaries["arms"][arm_name] = _aggregate_arm(per_lang_metrics, args.languages)

    _attach_paired_deltas(all_summaries, baseline_arm="M0_unconstrained", languages=args.languages)
    (out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    return all_summaries


def _aggregate_arm(per_lang: dict[str, Any], languages: Sequence[str]) -> dict[str, Any]:
    keys = [
        "chrf_pp", "bleu", "word_edit_rate", "strict_accept_pct", "hard_failure_pct",
        "coverage_pass_pct", "unk_output_pct", "oov_word_pct", "mean_max_ex_jaccard",
        "verses_per_sec", "effective_tok_per_sec", "cache_hit_pct", "grammar_compile_ms",
        "mean_forward_passes", "mean_tokens_per_pass",
    ]
    macro: dict[str, Any] = {}
    for k in keys:
        vals = [per_lang[l][k] for l in languages if k in per_lang[l]]
        if vals:
            macro[k] = round(float(np.mean(vals)), 3)
    return {"per_language": per_lang, "macro": macro}


def _attach_paired_deltas(
    summary: dict[str, Any], baseline_arm: str, languages: Sequence[str]
) -> None:
    arms = summary["arms"]
    if baseline_arm not in arms:
        return
    base_pl = arms[baseline_arm]["per_language"]
    for arm_name, arm_data in arms.items():
        if arm_name == baseline_arm:
            continue
        pl = arm_data["per_language"]
        chrf_diffs = [pl[l]["chrf_pp"] - base_pl[l]["chrf_pp"] for l in languages]
        oov_diffs = [pl[l]["oov_word_pct"] - base_pl[l]["oov_word_pct"] for l in languages]
        arm_data["paired_vs_baseline"] = {
            "baseline": baseline_arm,
            "chrf_pp_mean_diff": round(float(np.mean(chrf_diffs)), 3),
            "chrf_pp_boot95": [round(v, 3) for v in _paired_bootstrap_ci(chrf_diffs)],
            "oov_pct_mean_diff": round(float(np.mean(oov_diffs)), 2),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["1a", "1b", "2"], required=True)
    parser.add_argument("--corpus-dir", default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--manifest-dir", default="/home/clear/frontierrnd/slipstream-bench/runs/manifests")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--languages", nargs="+", default=list(PANEL_LANGUAGES.keys()))
    parser.add_argument("--n-per-lang", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=220)
    parser.add_argument("--arms", nargs="+", default=None)
    parser.add_argument("--smoke", action="store_true")
    # Track 1 args
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="gemma-4-26b")
    parser.add_argument("--parallel", type=int, default=1)
    # Track 2 args
    parser.add_argument("--hf-model-dir", default="/home/clear/models/Qwen3.5-9B")
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()

    if args.smoke:
        args.languages = [args.languages[0]] if args.languages else ["spa"]
        args.n_per_lang = 5

    if args.track in ("1a", "1b"):
        run_track1(args)
    else:
        run_track2(args)


if __name__ == "__main__":
    main()
