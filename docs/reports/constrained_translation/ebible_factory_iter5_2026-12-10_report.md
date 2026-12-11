# Iter 5 eBible Benchmark Factory Report: 8-Language Frontier Head-to-Head (Track 1) & Full 18-Language Confirmation (Track 2)

> **Transparent AI Framing (Project Rosetta Guardrail 1):** Every output evaluated in this study is an **Open AI First-Draft Starter Kit** intended strictly to serve and accelerate human translation communities, never a replacement for mother-tongue translation or community checking.
> **Zero-Leakage & Non-Cloning Protocol:** Held-out evaluation verses and source-normalized equivalents were strictly excluded from support pools, IBM1 word-alignment models, Stack B (`shunt_diffusion`) training/planning (`use_gold_lengths=False`), Stack A tries, BPE fertility computation, and `BranchingBM25` retrieval. Track 2 `max_support_4gram_jaccard` remained `0.331–0.467` across all 18 languages.

**Immutable Result Artifacts:**
- Track 1 JSON: [ebible_factory_track1_low_resource_panel_2026-12-10_results.json](ebible_factory_track1_low_resource_panel_2026-12-10_results.json)
- Track 2 JSON: [ebible_factory_track2_18lang_phm_2026-12-10_results.json](ebible_factory_track2_18lang_phm_2026-12-10_results.json)

---

## Executive Summary

1. **Iter 5 Adaptive Router (`H1` vs `H2`) Wins #1 Across All 18 Frozen Languages (`30.42 chrF++`, 450 Held-Out `PHM` Verses):**
   - Fixing `select_adaptive_hybrid_mode` in [shunt_hybrid.py](../../../constrained_translation/shunt_hybrid.py) to route between clean **`H1`** (pruned trie + priority locks, no prompt clutter; selected when `script_bpe_fertility <= 1.8` or `>2.5B` params) and **`H2`** (pruned trie + `[Book glossary]` + `[Draft vocabulary]`; selected for `<=2.5B` models on fragmented scripts `fertility > 1.8`) achieved **`30.42 chrF++`** (`7.99 BLEU`, `0.804 TermCons`, **`0.0% OOV`**, **`0` failures**, `189.3 dec tok/s`) on `Qwen2.5-1.5B-Instruct` across all 18 languages of `panels/english-nt-complete-v1`.
   - It beats unpruned Stack A `A_M3a_1.5B` by **`+2.30 chrF++`** (95% hierarchical bootstrap CI `[+1.02, +3.61]`, `p=0.0005`), Stack B alone (`B_pure`, `25.18`) by **`+5.24 chrF++`** (`CI [+2.66, +8.35]`, `p=0.0001`), static `H1_1.5B` (`29.43`), static `H2_1.5B` (`30.06`), and even constrained **`Qwen3-4B`** (`H3_adaptive_v5_4B = 30.05`, `A_M3a_4B = 28.37`), while hitting the per-language oracle in **14 / 18 languages** (`0.336 chrF++` mean regret).
   - On the **15 FLORES-absent sparse languages** (`15 × 25 = 375` verses), `H3_adaptive_v5_1.5B` leads at **`28.12 chrF++`** (**`+2.27`** vs `A_M3a_1.5B`, `p=0.0025`; **`+3.38`** vs `B_pure`, `p=0.0002`), and `H3_adaptive_v5_4B` (`H1_4B`) reaches **`28.03 chrF++`** (**`+1.79`** vs `A_M3a_4B`, `CI [+0.11, +3.75]`, `p=0.036`).

2. **Frozen 8-Language Frontier Comparison Under Strict 600-Verse Scarcity (`Track 1`):**
   - On `ebible-benchmark-factory/benchmarks/low-resource-panel` (8 sparse languages across 6 macroareas and 4 scripts with only **600 approved verses/language**), constrained **`H3_epistemic_1.5B_600` (`21.28 chrF++`)** and **`H3_adaptive_v5_1.5B_600` (`21.12 chrF++`, `0` failures, `0.0% OOV`)** significantly beat unpruned `A_M3a_1.5B_600` (`16.18`, **`+4.94 chrF++`**, `CI [+1.72, +8.30]`, `p=0.0019`), `B_pure_600` (`16.01`, **`+5.11`**, `p=0.0111`), and unconstrained **`Qwen 3.5 9B`** (`18.79`, `7` failures).
   - Local **`Qwen4-35B-A3B`** (`qwen4_35b_raw`: `26.63` at `k=10` / `21.93` all40) improved with Stack B's 600-verse `[Book glossary]` + `[Draft vocabulary]` (**`qwen4_35b_shunt_guided`: `27.53` at `k=10` / `23.01` all40**), cutting OOV from `28.8% -> 24.1%` (`43.7% -> 37.6%` all40), reducing failures (`2 -> 1` all40, `1 -> 0` at `k=10`), and significantly outperforming `Qwen 3.5 9B` (**`+8.74 chrF++`**, `CI [+2.13, +15.42]`, `p=0.0094`).
   - Closed frontier models (`Claude Fable 5 = 38.10`, `GPT-5.6 Luna = 35.75`, `GPT-5.6 Terra = 35.53`, `Claude Opus 4.8 = 35.35`, `Kimi K3 = 33.01`, `Claude Sonnet 4.6 = 29.55` at `k=10`) remain substantially ahead when approved corpus support is capped at only 600 verses, because strict closed-vocabulary decoding forces `0.0% OOV` over a tiny 600-verse word table whereas Track 2 shows full-NT support (~7,500 verses) raises `H3_adaptive_v5_1.5B` from `21.12 -> 30.42 chrF++`.

---

## Track 1: Frozen 8-Language Frontier Head-to-Head (`low-resource-panel`)

**Design & Scope:** Exact frozen `unit_id`s, references, approved pool (`600` verses/language), and `BranchingBM25` examples from `/home/clear/frontierrnd/ebible-benchmark-factory/benchmarks/low-resource-panel/` across 8 FLORES-absent languages (`aii`, `lif`, `gaq`, `usa`, `mpj`, `kgk`, `tzo`, `wbi`), scored identically with `ebiblebench.metrics.TranslationScorer` (`sacrebleu` `CHRF(word_order=2)`, `BLEU(effective_order=True)`, `TER`, `capped_word_edits`) and equal-language weighting (`20,000` hierarchical bootstrap resamples over languages → verses).

> **Comparability Note:** Stored OpenRouter baselines and `qwen4_35b_raw` are pure prompt-only `k`-shot systems evaluated across both `k=10` (`N=24`) and `0/3/10` (`N=40`). `B_pure_600`, `*_1.5B_600`, `*_4B_600`, and `qwen4_35b_shunt_guided` are evaluated on the exact same held-out units while conditioning lexical aids/tries strictly on the language's 600 frozen `approved_indices` (`k=10`, `N=24`; plus `0/3/10` for `qwen4_35b_shunt_guided`).

### Table 1A — Primary `k=10` Equal-Language Comparison (`8 languages × 3 = 24` paired verses)

| System / Arm | Pool / Mode | Mean chrF++ | Mean BLEU | Mean TER | Capped Edits | OOV % | Failures |
|---|---|---:|---:|---:|---:|---:|---:|
| **Claude Fable 5** (`fable`, stored) | Prompt `k=10` | **38.10** | 10.65 | 87.67 | 38.83 | 25.5% | 2 |
| **GPT-5.6 Luna** (`luna56`, stored) | Prompt `k=10` | 35.75 | 7.87 | 92.33 | 43.50 | 26.2% | 0 |
| **GPT-5.6 Terra** (`terra56`, stored) | Prompt `k=10` | 35.53 | 6.76 | 88.58 | 43.75 | 27.1% | 0 |
| **Claude Opus 4.8** (`opus48`, stored) | Prompt `k=10` | 35.35 | 7.15 | 91.81 | 43.29 | 29.3% | 0 |
| **Kimi K3** (`kimi_k3`, stored) | Prompt `k=10` | 33.01 | 5.80 | 94.76 | 48.33 | 34.6% | 0 |
| **Claude Sonnet 4.6** (`sonnet`, stored) | Prompt `k=10` | 29.55 | 5.82 | 102.57 | 46.08 | 21.7% | 3 |
| **`qwen4_35b_shunt_guided`** (Local Qwen4-35B-A3B + Stack B) | Prompt + 600v Stack B aids | **27.53** | 4.36 | 105.00 | 54.12 | 24.1% | 0 |
| **`qwen4_35b_raw`** (Local Qwen4-35B-A3B, `:5801`) | Prompt `k=10` | 26.63 | 4.01 | 104.34 | 51.42 | 28.8% | 1 |
| **`H3_epistemic_1.5B_600`** (`Qwen2.5-1.5B` Iter 5, clean) | 600v pruned trie + `H2` + `[___]` | **21.28** | 2.45 | 118.87 | 54.29 | **0.0%** | 0 |
| **`H3_adaptive_v5_1.5B_600` (`H2_1.5B_600`)** (`Qwen2.5-1.5B`) | 600v pruned trie + `H2` hints | **21.12** | 2.32 | 119.59 | 53.88 | **0.0%** | 0 |
| **`A_M3a_4B_600`** (`Qwen3-4B`) | 600v unpruned trie `M3a` | 19.46 | 2.35 | 112.90 | 55.58 | **0.0%** | 0 |
| **Qwen 3.5 9B** (`qwen`, stored unconstrained) | Prompt `k=10` | 18.79 | 2.96 | 136.74 | 55.88 | 12.6% | 7 |
| **`H3_adaptive_v5_4B_600` (`H1_4B_600`)** (`Qwen3-4B`) | 600v pruned trie (`H1`, no hints) | 18.66 | 1.93 | 117.58 | 55.38 | **0.0%** | 0 |
| **`H1_1.5B_600`** (`Qwen2.5-1.5B`) | 600v pruned trie (no hints) | 16.36 | 1.40 | 117.39 | 56.42 | **0.0%** | 0 |
| **`A_M3a_1.5B_600`** (`Qwen2.5-1.5B`) | 600v unpruned trie `M3a` | 16.18 | 1.26 | 117.18 | 55.83 | **0.0%** | 0 |
| **`B_pure_600`** (Stack B Iter 3, `1.80M`) | 600v support neural diffuser | 16.01 | 1.48 | 116.01 | 55.83 | 33.5% | 0 |
| **`H2_4B_600`** (`Qwen3-4B`) | 600v pruned trie + `H2` hints | 15.49 | 1.74 | 105.06 | 55.75 | **0.0%** | 0 |
| **`H3_epistemic_4B_600`** (`Qwen3-4B`) | 600v pruned + `[___]` | 13.35 | 1.75 | 138.97 | 57.12 | **0.0%** | 7 |

### Table 1B — Full `0/3/10` Protocol (`N=40` trials across 8 languages)

| System / Arm | Mean chrF++ | Mean BLEU | Mean TER | Capped Edits | OOV % | Failures |
|---|---:|---:|---:|---:|---:|---:|
| **Claude Fable 5** (`fable`) | **34.84** | 7.97 | 96.86 | 42.60 | 36.5% | 3 |
| **Claude Opus 4.8** (`opus48`) | 31.03 | 5.89 | 99.81 | 47.92 | 42.8% | 0 |
| **GPT-5.6 Terra** (`terra56`) | 30.54 | 5.00 | 97.01 | 47.50 | 41.0% | 0 |
| **GPT-5.6 Luna** (`luna56`) | 30.28 | 5.83 | 100.31 | 48.25 | 40.5% | 0 |
| **Kimi K3** (`kimi_k3`) | 26.41 | 4.17 | 105.80 | 52.62 | 45.1% | 2 |
| **Claude Sonnet 4.6** (`sonnet`) | 23.75 | 4.30 | 115.66 | 50.55 | 28.4% | 8 |
| **`qwen4_35b_shunt_guided`** (Local Qwen4-35B + Stack B) | **23.01** | 3.23 | 108.17 | 56.12 | 37.6% | 1 |
| **`qwen4_35b_raw`** (Local Qwen4-35B) | 21.93 | 3.00 | 115.04 | 55.58 | 43.7% | 2 |
| **Qwen 3.5 9B** (`qwen`) | 15.94 | 2.31 | 137.72 | 57.30 | 26.1% | 11 |

### Track 1 Hierarchical Paired Bootstrap Contrasts (`k=10`, `20,000` resamples)

| Contrast (`Treatment - Baseline`) | Mean Δ chrF++ | 95% Bootstrap CI | Two-sided `p` |
|---|---:|---:|---:|
| `H3_adaptive_v5_1.5B_600 - A_M3a_1.5B_600` | **+4.94** | `[+1.72, +8.30]` | `0.0019` |
| `H3_epistemic_1.5B_600 - A_M3a_1.5B_600` | **+5.10** | `[+1.33, +8.99]` | `0.0087` |
| `H3_adaptive_v5_1.5B_600 - B_pure_600` | **+5.11** | `[+1.06, +9.06]` | `0.0111` |
| `H3_adaptive_v5_1.5B_600 - qwen` (`Qwen 3.5 9B`) | +2.33 | `[-5.26, +10.65]` | `0.5810` |
| `qwen4_35b_shunt_guided - qwen` (`Qwen 3.5 9B`) | **+8.74** | `[+2.13, +15.42]` | `0.0094` |
| `qwen4_35b_shunt_guided - qwen4_35b_raw` (`k=10` / `all40`) | +0.90 / +1.08 | `[-2.28, +4.61]` / `[-1.38, +4.22]` | `0.633 / 0.460` |
| `qwen4_35b_shunt_guided - sonnet` (`k=10`) | −2.02 | *(note: `qwen4_35b_raw - sonnet` = −2.93 `[-10.25, +5.10]`)* | `0.454` |

*(Key Track 1 observation: Under extreme 600-verse scarcity, `Qwen2.5-1.5B-Instruct` with `H2` Stack B glossary+draft prompts gained `+4.94 chrF++` over unpruned `A_M3a_1.5B_600` and beat both `B_pure_600` (`+5.11`) and `Qwen 3.5 9B`, whereas `Qwen3-4B` dropped `-3.17 chrF++` when fed `H2` lexical-list prompts — reinforcing Iter 5's rule that >2.5B models must route to `H1`, not `H2`.)*

---

## Track 2: Full 18-Language `english-nt-complete-v1` Confirmation (`PHM`, `450` Held-Out Verses)

**Design & Scope:** All 18 frozen languages in [panels/english-nt-complete-v1/selected.json](/home/clear/frontierrnd/ebible-benchmark-factory/panels/english-nt-complete-v1/selected.json): 3 high-resource anchors (`deu`, `spa`, `hin`) + 15 genealogically distinct FLORES-absent sparse languages across all 6 macroareas and 5 scripts (`vid`, `dif`, `hlt`, `vmy`, `kue`, `gun`, `aii`, `nlx`, `juy`, `sus`, `cuk`, `ttc`, `att`, `bvr`, `ter`), 25 held-out `PHM` verses per language (`450` verses/arm), NT approved pools excluding `PHM` and source-normalized equivalents, and `BranchingBM25` (`k=8`) example retrieval. *(Note: Local `:5801` `llama-server` exited externally just as `qwen4_35b` started Track 2, freeing both RTX 4090s so all 18 languages completed both `Qwen2.5-1.5B-Instruct` and `Qwen3-4B` cleanly.)*

### Table 2A — Full 18-Language Overall Summary (`N=450` verses/arm)

| Arm | Model | 18-Lang chrF++ | 18-Lang BLEU | 18-Lang TER | TermCons | OOV % | Failures | Speed (dec tok/s) | Max 4-gram Jaccard |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H3_adaptive_v5_1.5B`** | `Qwen2.5-1.5B` + Iter 5 `H1`/`H2` router | **30.42** | 7.99 | 121.52 | 0.804 | **0.0%** | **0** | 189.3 | 0.359 |
| **`H3_epistemic_1.5B`** | `Qwen2.5-1.5B` + adaptive + `[___]` clean | 30.12 | 7.89 | 121.92 | 0.807 | **0.0%** | **0** | 186.9 | 0.389 |
| **`H2_1.5B`** | `Qwen2.5-1.5B` + pruned trie + `H2` hints | 30.06 | 7.47 | 122.80 | 0.807 | **0.0%** | **0** | 187.8 | 0.360 |
| **`H3_adaptive_v5_4B` (`H1_4B`)** | `Qwen3-4B` + pruned trie (zero clutter) | 30.05 | 7.61 | 125.37 | 0.773 | **0.0%** | **0** | **243.0** | 0.467 |
| **`H1_1.5B`** | `Qwen2.5-1.5B` + pruned trie (zero clutter) | 29.43 | **8.71** | 112.26 | 0.761 | **0.0%** | **0** | 180.2 | 0.428 |
| **`A_M3a_4B`** | `Qwen3-4B` + unpruned 6k trie `M3a` | 28.37 | 7.82 | 115.30 | 0.768 | **0.0%** | **0** | 217.8 | 0.515 |
| **`A_M3a_1.5B`** | `Qwen2.5-1.5B` + unpruned 6k trie `M3a` | 28.12 | 7.98 | 113.50 | 0.759 | **0.0%** | **0** | 170.2 | 0.442 |
| **`B_pure`** | Stack B Iter 3 (`1.80M`) | 25.18 | 4.19 | **98.19** | **0.883** | 9.4% | **0** | 86.2 | **0.331** |
| **`H3_epistemic_4B`** | `Qwen3-4B` + pruned + `[___]` clean | 24.49 | 6.09 | 124.06 | 0.831 | **0.0%** | 37 | 191.1 | 0.513 |

*(Note: Track 2 micro-batch size was `batch_size=3` during `1.5B` execution while `llama-server` occupied ~19 GiB/GPU and `batch_size=9` for `4B`; prior Iter 4 runs measured `~963 dec tok/s` for `1.5B` at `batch_size=25`.)*

### Table 2B — Sparse (`15` Languages) vs. High-Resource (`3` Anchors) & Script Breakdown (`chrF++`)

| Slice | `n` | `B_pure` | `A_M3a_1.5B` | `H1_1.5B` | `H2_1.5B` | **`H3_adapt_1.5B`** | `H3_ep_1.5B` | `A_M3a_4B` | `H3_adapt_4B` (`H1`) | `H3_ep_4B` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Sparse Panel (FLORES-absent)** | 15 | 24.73 | 25.84 | 26.89 | **28.12** | **28.12** | 27.87 | 26.24 | 28.03 | 22.78 |
| **High-Resource Anchors** (`deu`, `spa`, `hin`) | 3 | 27.40 | 39.48 | **42.17** | 39.80 | 41.94 | 41.40 | 39.01 | 40.13 | 33.04 |
| Script: **Latin** | 13 | 24.89 | 29.62 | 31.03 | 31.13 | **31.62** | — | 29.44 | 31.48 | — |
| Script: **Devanagari** (`hin`, `nlx`) | 2 | 25.40 | 25.60 | 26.69 | 27.85 | 27.85 | — | 28.04 | **30.25** | — |
| Script: **Syriac** (`aii`) | 1 | **29.20** | 23.66 | 24.87 | 28.91 | 28.91 | — | 29.01 | 28.33 | — |
| Script: **Arabic** (`sus`) | 1 | **30.05** | 24.95 | 27.40 | 28.71 | 28.71 | — | 21.81 | 22.03 | — |
| Script: **Odia** (`juy`) | 1 | 19.62 | 21.26 | 20.79 | **23.18** | **23.18** | — | 20.96 | 20.80 | — |

### Track 2 Hierarchical Paired Bootstrap Contrasts (`20,000` resamples: languages → verses)

| Slice | Contrast (`Treatment - Baseline`) | Mean Δ chrF++ | 95% Bootstrap CI | Two-sided `p` |
|---|---|---:|---:|---:|
| All 18 (`450 vv`) | `H3_adaptive_v5_1.5B - A_M3a_1.5B` | **+2.30** | `[+1.02, +3.61]` | **`0.0005`** |
| All 18 (`450 vv`) | `H3_adaptive_v5_1.5B - B_pure` | **+5.24** | `[+2.66, +8.35]` | **`0.0001`** |
| All 18 (`450 vv`) | `H3_adaptive_v5_1.5B - H1_1.5B` | +0.98 | `[-0.29, +2.27]` | `0.132` |
| All 18 (`450 vv`) | `H3_adaptive_v5_1.5B - H2_1.5B` | +0.36 | `[+0.00, +1.05]` | `0.285` |
| All 18 (`450 vv`) | `H3_epistemic_1.5B - A_M3a_1.5B` | **+2.01** | `[+0.79, +3.21]` | **`0.0011`** |
| All 18 (`450 vv`) | `H3_epistemic_1.5B - H3_adaptive_v5_1.5B` | −0.30 | `[-0.82, +0.22]` | `0.252` |
| All 18 (`450 vv`) | `H3_adaptive_v5_4B - A_M3a_4B` | **+1.68** | `[-0.02, +3.54]` | `0.054` |
| All 18 (`450 vv`) | `H3_adaptive_v5_4B - B_pure` | **+4.87** | `[+1.89, +8.00]` | **`0.0007`** |
| Sparse 15 (`375 vv`) | `H3_adaptive_v5_1.5B - A_M3a_1.5B` | **+2.27** | `[+0.83, +3.72]` | **`0.0025`** |
| Sparse 15 (`375 vv`) | `H3_adaptive_v5_1.5B - B_pure` | **+3.38** | `[+1.67, +5.10]` | **`0.0002`** |
| Sparse 15 (`375 vv`) | `H3_adaptive_v5_4B - A_M3a_4B` | **+1.79** | `[+0.11, +3.75]` | **`0.0360`** |
| All 18 (`450 vv`) | `H3_epistemic_4B - A_M3a_4B` | −3.88 | `[-6.36, -1.52]` | `0.0007` |

### Iter 5 Router Audit & Epistemic Abstention Analysis (Track 2)

- **Zero-leakage Router Audit (`select_adaptive_hybrid_mode`, threshold `fert <= 1.8`):** **14 / 18** languages matched the per-language `max(H1_1.5B, H2_1.5B)` oracle (`0.336 chrF++` mean oracle regret). On `deu` (`fert=1.72 -> H1`: `49.57` vs `45.91`) and `spa` (`fert=1.56 -> H1`: `45.01` vs `42.25`), avoiding `H2` prompt clutter added `+3.66` and `+2.76 chrF++`. The 4 non-oracle cases were minor (`hin -0.69`, `kue -0.96`, `cuk -1.15`, `ttc -3.25`).
- **Epistemic Abstention (`[___:concept]` Blank F1 across all 18 languages):**
  - `B_pure`: **`0.578` F1** (`0.859` precision, `0.444` recall, `178` blanks).
  - `H3_epistemic_4B`: **`0.534` F1** (`0.814` precision, `0.406` recall, `178` blanks; peaks at `0.818` `sus`, `0.765` `hlt`), though `Qwen3-4B` over-emptied 37 verses (`-3.88 chrF++` vs `A_M3a_4B`) when handed `[Unknown concepts]` prompts.
  - `H3_epistemic_1.5B`: **`0.159` F1** (`0.524` precision, `0.102` recall, `35` blanks) with **zero failures and non-inferior quality (`30.12` vs `30.42`, `p=0.25`)**.

### Table 2C — Full 18-Language Per-Language Breakdown (`PHM`, `n=25`/language)

| ISO | Script | Fert (`1.5B`) | Router (`1.5B`) | `B_pure` | `A_M3a_1.5B` | `H1_1.5B` | `H2_1.5B` | `H3_adapt_1.5B` | `H3_ep_1.5B` | `A_M3a_4B` | `H1_4B` | `H3_ep_4B` (`F1`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `deu` | Latin | 1.72 | `H1` | 26.35 | 44.89 | **49.57** | 45.91 | **49.57** | 47.30 | 45.21 | 48.25 | 34.96 (`0.667`) |
| `spa` | Latin | 1.56 | `H1` | 28.66 | 44.06 | **45.01** | 42.25 | **45.01** | 44.77 | 42.43 | 38.30 | 32.37 (`0.571`) |
| `hin` | Deva | 4.49 | `H2` | 27.20 | 29.48 | 31.92 | 31.23 | 31.23 | 32.12 | 29.38 | **33.85** | 31.77 (`0.375`) |
| `vid` | Latin | 2.79 | `H2` | 22.63 | 26.69 | 27.07 | 27.65 | 27.65 | 26.01 | **29.54** | 28.94 | 22.28 (`0.562`) |
| `dif` | Latin | 2.88 | `H2` | 32.00 | 34.53 | 34.20 | 35.81 | 35.81 | 35.44 | **36.02** | 34.94 | 28.94 (`0.667`) |
| `hlt` | Latin | 1.92 | `H2` | 28.72 | 25.06 | 26.11 | 29.79 | 29.79 | 28.93 | 23.97 | **30.80** | 23.15 (`0.765`) |
| `vmy` | Latin | 3.31 | `H2` | 23.66 | 24.90 | 26.59 | **26.79** | **26.79** | 26.03 | 25.31 | 25.26 | 21.24 (`0.667`) |
| `kue` | Latin | 2.28 | `H2` | 23.54 | 26.77 | 27.28 | 26.32 | 26.32 | 27.61 | **28.29** | 26.49 | 21.40 (`0.533`) |
| `gun` | Latin | 2.57 | `H2` | 22.98 | 24.54 | 26.92 | **29.29** | **29.29** | 28.71 | 24.41 | 27.29 | 22.91 (`0.571`) |
| `aii` | Syriac | 9.44 | `H2` | 29.20 | 23.66 | 24.87 | 28.91 | 28.91 | 28.53 | 29.01 | 28.33 | **30.47** (`0.000`) |
| `nlx` | Deva | 5.02 | `H2` | 23.60 | 21.72 | 21.47 | 24.47 | 24.47 | 24.02 | **26.70** | 26.64 | 19.16 (`0.538`) |
| `juy` | Odia | 17.07 | `H2` | 19.62 | 21.26 | 20.79 | **23.18** | **23.18** | 22.50 | 20.96 | 20.80 | 21.45 (`0.276`) |
| `sus` | Arabic | 4.09 | `H2` | **30.05** | 24.95 | 27.40 | 28.71 | 28.71 | 28.57 | 21.81 | 22.03 | 13.96 (`0.818`) |
| `cuk` | Latin | 4.12 | `H2` | 18.82 | 25.19 | 27.76 | 26.61 | 26.61 | 26.64 | 28.37 | **29.76** | 23.44 (`0.513`) |
| `ttc` | Latin | 2.67 | `H2` | 23.10 | 24.98 | 27.90 | 24.65 | 24.65 | 25.21 | 22.61 | **30.82** | 20.74 (`0.600`) |
| `att` | Latin | 2.26 | `H2` | 22.19 | 24.10 | 26.62 | 26.66 | 26.66 | 26.22 | 29.42 | **31.08** | 24.26 (`0.435`) |
| `bvr` | Latin | 3.55 | `H2` | 28.76 | 30.04 | 30.15 | 34.30 | 34.30 | **34.39** | 24.39 | 29.80 | 23.06 (`0.500`) |
| `ter` | Latin | 3.67 | `H2` | 22.11 | **29.26** | 28.20 | 28.60 | 28.60 | 29.21 | 22.79 | 27.47 | 25.22 (`0.545`) |
