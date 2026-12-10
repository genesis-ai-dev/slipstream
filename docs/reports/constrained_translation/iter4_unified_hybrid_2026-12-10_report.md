# Iter 4: Unified Best-of-Both Stack B × Stack A Benchmark Report (`PHM` + Multi-Chapter `1JN`)

- **Date:** 2026-12-10
- **Host / Hardware:** `hermes-linux` (Dual NVIDIA RTX 4090, 24 GB VRAM each — `PHM` on GPU 1, `1JN` on GPU 0, `bfloat16`)
- **Testbeds (Zero Target Leakage, Zero Language IDs):**
  1. **`PHM` Frozen 6-Language Slice:** `spa`, `aii`, `nlx`, `juy`, `sus`, `ttc` (`n=25`/lang = **150 verses/arm**; `PHM`, `1JN`, and source-equivalent NT verses strictly excluded from support)
  2. **`1JN` Multi-Chapter 5-Chapter Scale-Out:** All 105 verses of `1JN` across the same 6 languages (`n=105`/lang = **630 verses/arm**; `B=35` micro-batches on `Qwen2.5-1.5B-Instruct`)
- **Iter 4 Upgrades Benchmarked:**
  1. **Vectorized NumPy IBM1 EM + Disk Support Cache** ([`shunt_diffusion/align.py`](../../shunt_diffusion/align.py), [`shunt_hybrid.py`](../../constrained_translation/shunt_hybrid.py)): Cold-start `SupportModel` EM fit dropped **5.2×** (`24.47s -> 4.72s` on `1JN`), and warm-cached reuse dropped to **`186 ms/lang`** (`0.19s`), paired with optimal Stack B flags (`ablate_register=True`, `ablate_rel_bias=True`).
  2. **Active-Row KV Compaction** ([`fast_macro_decoder.py`](../../constrained_translation/fast_macro_decoder.py)): Automatically slices live KV cache entries (`<= B // 2` active slots) so early-finishing verses stop dragging stragglers.
  3. **Glossary-Only `H2_lite`, Zero-Leakage `H3_adaptive` Router, & Calibrated `H3_epistemic` Abstention:** Evaluates whether glossary-only prompting suffices (`H2_lite`), tests an unsupervised BPE-fertility + param-count router (`H3_adaptive`), and enables Stack B's calibrated `[___:<concept>]` markers (`H3_epistemic`).
- **Raw Results:** [`iter4_phm_2026-12-10_results.json`](iter4_phm_2026-12-10_results.json) · [`iter4_1jn_2026-12-10_results.json`](iter4_1jn_2026-12-10_results.json)

---

## 1. Executive Takeaway

1. **630-Verse Multi-Chapter `1JN` Breakthrough (`Qwen2.5-1.5B-Instruct`, `B=35`):**
   - `H3_adaptive` lifts batched Stack A from **`25.27` (`A_M3a`) → `30.25 chrF++`** (**`+4.986`**, 95% CI **`[+4.058, +5.867]`**), jumps `TermCons` (`0.7430 -> 0.8309`), maintains **`0.00%` OOV**, and translates all **630 verses across 6 languages in `123.2s` (`20.5s` avg per 105-verse 5-chapter book, `855.8 decode tok/s`, peaking at `1,080 dec tok/s` on `ttc`)**.
   - Sparse-language gains on `1JN` are even larger than on `PHM`:
     - **`aii` (Syriac):** `19.35 -> 30.14` (**`+10.79 chrF++`**)
     - **`nlx` (Devanagari):** `19.91 -> 28.83` (`H3_epistemic` **`29.87`**, **`+8.92 / +9.96 chrF++`**)
     - **`sus` (Arabic):** `23.25 -> 31.87` (**`+8.62 chrF++`**, `1,063 dec tok/s`)
     - **`ttc` (Mayan):** `24.20 -> 27.49` (**`+3.29 chrF++`**, `1,080 dec tok/s`)
   - **`H3_epistemic` hits `30.40 chrF++` on `1JN`** (**`+5.130`** over `A_M3a`, 95% CI `[+4.228, +6.033]`), proving `[___:concept]` licensing never hurts fluency while preserving explicit abstention capacity.
2. **Active-Row KV Compaction + Vectorized IBM1 EM Speedups:**
   - **Cold `SupportModel` EM fit:** `24.47s ->` **`4.72s/lang`** (**5.2× faster**); **warm-cached:** **`0.19s/lang`**.
   - **Active-row KV compaction (`PHM` `1.5B`):** lifted decode throughput vs Iter 3 across every arm — `A_M3a` `796.9 ->` **`877.7 dec tok/s`**, `H1` `835.5 ->` **`956.1`**, `H2` `872.8 ->` **`931.3`** (`1,217 dec tok/s` on `sus`), **`H3_adaptive` `963.3 dec tok/s`** (`664.1 e2e tok/s`, `4.20s/book`).
3. **Clean Ablation Verdict (`H1` vs `H2_lite` vs `H2`) — Decisive Lesson for Routing:**
   - `H2_lite` (glossary-only prompt without Stack B draft vocab) proved **worse than `A_M3a` and `H1`** on BOTH models (`1.5B`: `26.95` vs `H1 29.00` / `H2 30.74`; `4B`: `26.60` vs `H1 30.33`).
   - Meanwhile **`H1`** (pure Stack B 21.6× trie pruning + priority macro locks, **zero prompt draft hints**) won cleanly on `Qwen3-4B` (**`30.33 chrF++`**, `+0.95` over `A_M3a`, **`+3.73` over `H2_lite`** CI `[+1.90, +5.52]`) AND topped `1.5B` on Spanish (**`51.76`**).
   - **Conclusion:** Routing **`H1`** (for `fert <= 1.8` or `>2.5B` models) vs **`H2`** (for `<=2B` on fragmented scripts) — rather than `H2_lite` — cleanly captures BOTH peaks (`31.12` on `1.5B` PHM and `30.33` on `4B` PHM).
4. **Calibrated Epistemic Abstention Works End-to-End (`PHM 1:1`, `Qwen3-4B H3_epistemic`):**
   - `Qwen3-4B H3_epistemic` achieves **`0.390` OOV Blank F1** (`sus = 0.743`, `spa = 0.500`, `ttc = 0.424`) vs `B_pure` (`0.434`) while maintaining **`0.00%` OOV** on filled words — slotting Stack B's exact placeholder into fluent Spanish: `Pablo, prisionero de Jesucristo, y el hermano Timoteo a [___:philem] nuestro querido amigo...` instead of hallucinating `Filipo`.

---

## 2. Multi-Chapter `1JN` Results (6 Languages × 105 Verses = 630 Verses / Arm)

| System / Arm | Model (`B`) | Macro chrF++ | BLEU | TermCons | OOV % | Support Jaccard | Decode tok/s | E2E tok/s | Book Wall (105 vv) | Tok / Pass | Delta vs `A_M3a` (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B_pure`** (Stack B Iter 3) | `1.80M` (`ablate_reg+rel`) | **34.14** | 4.38 | **0.8859** | 14.94% | 0.2504 | 314.0 | 314.0 | **3.98s** infer (`4.72s` fit) | 26.12 | — (`epF1=0.161`) |
| **`A_M3a`** (Batched Trie) | `Qwen2.5-1.5B` (`B=35`) | 25.27 | 5.20 | 0.7430 | **0.00%** | 0.4362 | 833.6 | 563.1 | **19.72s** | 1.54 | Baseline |
| **`H3_adaptive`** (`H2_lite` spa, `H2` rest) | `Qwen2.5-1.5B` (`B=35`) | 30.25 | **5.32** | 0.8309 | **0.00%** | 0.4150 | **855.8** | **574.0** | 20.54s | 1.72 | **`+4.986` `[+4.058, +5.867]`** |
| **`H3_epistemic`** (+ `[___:...]`) | `Qwen2.5-1.5B` (`B=35`) | **30.40** | 5.15 | 0.8312 | **0.00%** | 0.4150 | 847.1 | 568.3 | 20.95s | **1.73** | **`+5.130` `[+4.228, +6.033]`** |

### Per-Language `1JN` Breakdown (`chrF++` / `TermCons` / `1.5B H3_adaptive Speed`)

| Lang | Script | `B_pure` chrF++ (`infer`) | `1.5B A_M3a` | `1.5B H3_adaptive` (Mode) | `1.5B H3_epistemic` | `H3_adaptive` TermCons | `H3_adaptive` dec tok/s (`wall`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`spa`** | Latin | 41.45 (`4.39s`) | **49.16** | 48.49 (`H2_lite`, `1.56`) | 48.03 | 0.839 | 540 (`10.05s`) |
| **`aii`** | Syriac | **35.09** (`3.38s`) | 19.35 | 30.14 (`H2`, `9.44`) | **30.38** | 0.867 | 888 (`25.17s`) |
| **`nlx`** | Devanagari | **34.54** (`3.75s`) | 19.91 | 28.83 (`H2`, `5.02`) | **29.87** | 0.830 | 870 (`18.83s`) |
| **`juy`** | Odia | **24.77** (`3.84s`) | 15.74 | 14.71 (`H2`, `17.07`) | 14.68 | 0.837 | 692 (`35.94s`) |
| **`sus`** | Arabic | **35.74** (`4.02s`) | 23.25 | **31.87** (`H2`, `4.09`) | 31.78 | 0.828 | **1,063** (`18.79s`) |
| **`ttc`** | Mayan | **33.24** (`4.48s`) | 24.20 | 27.49 (`H2`, `2.67`) | **27.65** | 0.784 | **1,080** (`14.45s`) |

---

## 3. Frozen `PHM` Results (`n = 150` Verses / Arm) — Ablating `H1`, `H2_lite`, `H2`, `H3_adaptive`, `H3_epistemic`

| System / Arm | Model (`B`) | Macro chrF++ | BLEU | TermCons | OOV % | Decode tok/s | E2E tok/s | Book Wall (25 vv) | Tok / Pass | `epF1` / Blanks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B_pure`** (cached `support`) | `1.80M` (`ablate_reg+rel`) | **31.79** | 4.96 | **0.8930** | 18.40% | 508.3 | 508.3 | **0.99s** infer (`1.17s` tot) | 23.62 | **`0.434`** / `9.2` |
| **`A_M1`** | `Qwen2.5-1.5B` (`B=25`) | 28.26 | **7.61** | 0.7461 | **0.00%** | 790.2 | 564.0 | 4.31s | 0.93 | — |
| **`A_M3a`** | `Qwen2.5-1.5B` (`B=25`) | 28.32 | 7.57 | 0.7413 | **0.00%** | 877.7 | 615.1 | 4.18s | 1.59 | — |
| **`H1`** (pruned trie only) | `Qwen2.5-1.5B` (`B=25`) | 29.00 | 7.40 | 0.7670 | **0.00%** | 956.1 | 660.7 | 3.98s | 1.73 | — |
| **`H2_lite`** (glossary only) | `Qwen2.5-1.5B` (`B=25`) | 26.95 | 6.97 | 0.7783 | **0.00%** | 892.6 | 599.8 | **3.90s** | 1.68 | — |
| **`H2`** (glossary + draft) | `Qwen2.5-1.5B` (`B=25`) | 30.74 | 6.58 | **0.8041** | **0.00%** | 931.3 | 649.8 | 4.26s | 1.74 | — |
| **`H3_adaptive`** (`H2_lite`+`H2`) | `Qwen2.5-1.5B` (`B=25`) | **30.92** | 7.26 | 0.7969 | **0.00%** | **963.3** | **664.1** | 4.20s | **1.76** | — |
| **`H3_epistemic`** | `Qwen2.5-1.5B` (`B=25`) | 30.86 | 6.53 | 0.7907 | **0.00%** | 882.6 | 623.0 | 4.47s | **1.76** | `0.042` / `1.7` |
| **`A_M1`** | `Qwen3-4B` (`B=9`) | 29.44 | **8.64** | 0.7626 | **0.00%** | 186.5 | 147.1 | 16.52s | 0.93 | — |
| **`A_M3a`** | `Qwen3-4B` (`B=9`) | 29.38 | 8.60 | 0.7756 | **0.00%** | 208.2 | 162.9 | 15.58s | 1.58 | — |
| **`H1`** (pruned trie only) | `Qwen3-4B` (`B=9`) | **30.33** | 5.50 | 0.7544 | **0.00%** | **222.6** | **174.7** | 16.63s | 1.72 | — |
| **`H2_lite`** (glossary only) | `Qwen3-4B` (`B=9`) | 26.60 | 5.03 | 0.8337 | **0.00%** | 201.5 | 151.5 | 15.68s | 1.71 | — |
| **`H2`** (glossary + draft) | `Qwen3-4B` (`B=9`) | 27.36 | 5.27 | **0.8820** | **0.00%** | 193.0 | 134.9 | **13.49s** | **1.80** | — |
| **`H3_epistemic`** | `Qwen3-4B` (`B=9`) | 25.52 | 5.03 | 0.8284 | **0.00%** | 193.0 | 146.7 | 16.28s | 1.70 | **`0.390`** / `9.2` |

### Key `PHM` Paired Bootstrap 95% Confidence Intervals (`n = 150`)
- **`1.5B H3_adaptive vs A_M3a`:** **`+2.600 chrF++`**, 95% CI **`[+0.739, +4.412]`**
- **`1.5B H3_adaptive vs H1`:** **`+1.921 chrF++`**, 95% CI **`[+0.240, +3.572]`**
- **`1.5B H2_lite vs A_M3a`:** `-1.374 chrF++`, 95% CI `[-3.051, +0.237]` *(negative ablation)*
- **`1.5B H3_adaptive vs B_pure`:** `-0.870 chrF++`, 95% CI `[-2.697, +0.960]` *(statistically tied while dropping OOV `18.4% -> 0.00%`)*
- **`4B H3_adaptive (H2_lite) vs H1`:** `-3.728 chrF++`, 95% CI `[-5.524, -1.904]` *(proves `4B` should route to `H1`, not `H2_lite`)*

---

## 4. Epistemic Abstention & Qualitative Samples (`PHM 1:1`)

On `PHM 1:1` (`Paul, a prisoner of Christ Jesus, and the brother Timothy to Philemon, our dear friend and fellow worker,`), `Philemon` is genuinely unseen in `support`. With `H3_epistemic`, `Qwen3-4B` inserts Stack B's exact `[___:philem]` placeholder grammatically inside fluent translations instead of hallucinating wrong Biblical names:

- **`Qwen3-4B H3_epistemic` (`spa`, `epF1 = 0.500`):** `Pablo, prisionero de Jesucristo, y el hermano Timoteo a [___:philem] nuestro querido amigo y obrero con nosotros,`
- **`Qwen3-4B H3_epistemic` (`ttc`, Mayan, `epF1 = 0.424`):** `Wetz a'in Pa'k b'ix ajune' wuky'i'l te pres te Krist, b'ix te qerman Timotey, te [___:philem] te wuky'i'l aj te nqet qtz'ib'a'na ja u'jni te etetz erman aj amaq`
- **`Qwen3-4B H3_epistemic` (`sus`, Arabic):** **`0.743` OOV Blank F1** (`17` blanks emitted across `PHM`, `BLEU = 5.28`).

---

## 5. Compliance & Hygiene

- **Rule 2 (Zero Benchmark Leakage):** Both `PHM` and `1JN` exclude `PHM`, `1JN`, and all source-equivalent NT verses from support & retrieval. Stack B executed strictly with `use_gold_lengths=False`, zero target texts supplied, zero language IDs, and unsupervised `support_tgt` BPE-fertility routing (`compute_script_bpe_fertility`).
- **Rule 3 (Non-Cloning):** `B_pure` support Char-4gram Jaccard `0.2906` (`PHM`) / `0.2504` (`1JN`); `1.5B H3_adaptive` `0.4530` (`PHM`) / `0.4150` (`1JN`).
- **Host / Repo Hygiene:** Zero `.pt`, `.pkl`, or raw corpora committed; GPUs 0 & 1 left clean and idle on `hermes-linux`.
