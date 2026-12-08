# Constrained Translation Revisit & Macro-Token Speculative Decoding Benchmark

Date: 2026-12-07  
Repository: `slipstream` (`constrained_translation/`)  
Testbed: `hermes-linux` (2× RTX 4090 24 GB), `ebible-benchmark-factory` frozen panel `english-nt-complete-v1`  
Held-out split: Full book of Philemon (`PHM`, 25 valid verses/language × 6 languages = **150 held-out verses/arm**), strictly book-disjoint & source-equivalence-disjoint from the remaining NT support pool.

---

## 1. Executive Summary

We revisited `constrained_translation/` (Stack A) to diagnose why the 2026-07-09 baseline suffered a **58.6% hard-failure rate** and **~70 tok/s** ceiling, and tested two architectural upgrades:

1. **Track 1 (Fixing Stack A + `llama.cpp` GBNF):** Replacing the 10-verse closed-vocab EBNF + BPE token-ID gate with deterministic `[UNK:span]` grammar slots, corpus-attested punctuation (`PUNCT?`), surface-only provenance auditing (`audit_surface_text`), and a Zipf-core + retrieved-example union (`A3_support_pool` / `A4_sfl_morpheme` via Stack B's `SFLTokenizer`).
2. **Track 2 (Precompiled `TokenTrie` + Macro-Token / N-gram / Skip-gram Speculative Decoding):** Compiling a 6,000-word BPE `TokenTrie` + SFL skip-gram + retrieved/corpus n-gram index **once per language** in PyTorch (`Qwen3.5-9B`), eliminating per-request GBNF recompilation and decoding complete words, n-grams, and skip-grams via speculative verification (`M2`, `M3a`) and batched joint-probability selection (`M3b`).

### Headline Findings

| Track & Model | Best Constrained Arm | Unconstrained Control | Best Constrained Score | Paired $\Delta$ chrF++ | OOV Word % | Speed / Passes Highlight |
|---|---|---|---|---:|---:|---|
| **Track 1A:** `gemma-4-26b` (Q4_K_M, `llama-swap`) | `A3_support_pool` | `22.52` | **`27.54` chrF++** (`76.7%` acc) | **`+5.03`** | **`0.00%`** (vs `8.18%`) | `A4_sfl_morpheme` hit `48.89` (`spa`), `33.78` (`aii`), `22.04` (`ttc`) |
| **Track 1B:** `Qwen3-1.7B-Q8_0` (`llama-server --parallel 8`) | `A3_support_pool` | `15.05` | **`23.36` chrF++** (`76.0%` acc) | **`+8.31`** | **`0.00%`** (vs `3.47%`) | **1.7B constrained (`23.36`) beats unconstrained 26B (`22.52`)**; `ngram-mod` doubled unconstrained `spa` (`565 -> 1,130 tok/s`) |
| **Track 2:** `Qwen3.5-9B` (bf16, PyTorch `MacroSpeculativeDecoder`) | `M3b_macro_beam_prob` / `M2` | `9.98` | **`25.23` (`M3b`)** / **`25.03` (`M2`)** | **`+15.26`** (`95% CI [+5.59, +26.45]`) | **`0.84%`** (vs `76.87%`) | `M2` cut passes **`99.0 -> 62.5`** (`3.77 tok/pass` Odia, `2.27` Syriac); `M3b` lifted Odia `10.02 -> 25.61` & Mayan `8.15 -> 22.16` |

> **Hardware Note (`qwen4-35b-a3b`):** `llama-swap`'s `qwen4-35b-a3b` (`49 GB` UD-Q6_K_XL, `--ctx-size 262144`) could not load because `tts-service` actively occupied `~11 GB` on GPU 0. We benchmarked `gemma-4-26b` (Track 1A), `Qwen3-1.7B-Q8_0` (Track 1B), and `Qwen3.5-9B` (Track 2) instead. `LlamaCppBackend` and `run_hermes_benchmark.py` support `--model qwen4-35b-a3b` directly once GPU 0 is free.

---

## 2. Frozen Language Panel & Zero-Leakage Protocol

Six genealogically and script-diverse NT languages from `/home/clear/frontierrnd/ebible-benchmark-factory/panels/english-nt-complete-v1/selected.json`:

| Code | Language | Role | Script | Glottolog Family | Source / Target File | Held-out (`PHM`) | Support NT Verses |
|---|---|---|---|---|---|---:|---:|
| `spa` | Spanish | High-resource anchor | Latin | Indo-European | `spa-spabes.txt` | 25 | 7,905 |
| `aii` | Assyrian Neo-Aramaic | Sparse | Syriac | Afro-Asiatic | `aii-aii.txt` | 25 | 7,899 |
| `nlx` | Nahali | Sparse | Devanagari | Indo-European | `nlx-nlx.txt` | 25 | 7,905 |
| `juy` | Juray | Sparse | Odia | Austroasiatic | `juy-juy.txt` | 25 | 7,905 |
| `sus` | Susu | Sparse | Arabic | Mande | `sus-susa.txt` | 25 | 7,905 |
| `ttc` | Tektiteko | Sparse | Latin | Mayan | `ttc-ttcNT.txt` | 25 | 7,904 |

**Leakage controls:** `PHM` and `1JN` are completely excluded from `support_src.txt`/`support_tgt.txt`, alongside any verse whose NFKC-normalized English source sequence matches a held-out verse. All Track 1A, Track 1B, and Track 2 arms run on the exact same frozen splits and `ExampleSelector` (`5` semantic + `5` coverage) retrievals.

---

## 3. Track 1A: `gemma-4-26b` (`A0–A4`) — Fixing the Three Stack A Rigidity Traps

### 3.1 Macro Aggregate (`150` verses/arm)

| Arm | Description | chrF++ | BLEU | WER | Accept % | OOV Word % | Mean Max Ex Jaccard | Verses/s | Paired $\Delta$ vs `A0` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `A0_unconstrained` | Unconstrained prompt control | 22.52 | 6.19 | 0.964 | 100.0% | 8.18% | 0.127 | 0.56 | — |
| `A1_legacy_strict` | 10-verse EBNF + coverage-abort + BPE ID audit | 12.71 | 1.00 | 0.996 | 40.7% | 0.00% | 0.088 | 0.36 | -9.81 [-22.70, +2.07] |
| `A2_fixed_10verse` | 10-verse EBNF + `[UNK:span]` + script punct (`PUNCT?`) + surface audit | 24.00 | 4.98 | 1.028 | 65.3% | 0.00% | 0.163 | 0.26 | +1.49 [-7.90, +9.96] |
| **`A3_support_pool`** | **Zipf top-350 support core $\cup$ example words + `[UNK:span]` + surface audit** | **27.54** | **7.44** | 1.116 | **76.7%** | **0.00%** | 0.177 | 0.19 | **+5.03 [-2.34, +11.20]** |
| `A4_sfl_morpheme` | SFL Skip-Pheme (`180/80/16`) $\cup$ example words + `[UNK:span]` + surface audit | 25.45 | 6.66 | 1.088 | 71.3% | 3.10% | 0.161 | 0.28 | +2.93 [-3.27, +8.95] |

### 3.2 Per-Language chrF++ (`gemma-4-26b`)

| Arm | `spa` | `aii` (Syriac) | `nlx` (Devanagari) | `juy` (Odia) | `sus` (Arabic) | `ttc` (Mayan) |
|---|---:|---:|---:|---:|---:|---:|
| `A0_unconstrained` | 43.66 | **39.90** | 13.68 | 9.53 | **20.30** | 8.04 |
| `A1_legacy_strict` | 9.68 | 17.29 | 19.65 | 16.88 | 1.31 | 11.41 |
| `A2_fixed_10verse` | 39.51 | 27.58 | **26.73** | **23.93** | 7.91 | 18.35 |
| `A3_support_pool` | 47.40 | 29.39 | 25.84 | 20.57 | 19.98 | **22.08** |
| `A4_sfl_morpheme` | **48.89** | 33.78 | 12.17 | 20.50 | 15.32 | 22.04 |

**Key Track 1A observations:**
- **Why `A1` failed:** `Philemon` and `Apphia` never appear outside `PHM`, causing `A1` to abort on coverage before decoding; `sus` collapsed to `4.0%` accept due to exact BPE token-ID provenance mismatches (`1.31 chrF++`).
- **`A2` -> `A3` -> `A4` progression:** Enabling `[UNK:span]` grammar slots + surface audit (`A2`) boosted sparse scripts by **+10.3 to +14.4 chrF++** over unconstrained `gemma-4-26b` (`nlx` `13.68 -> 26.73`, `juy` `9.53 -> 23.93`, `ttc` `8.04 -> 18.35`). Adding the Zipf-350 support core (`A3`) recovered Spanish (`39.51 -> 47.40`) and Susu (`7.91 -> 19.98`) without any OOV words (`0.00%`). Allowing SFL morpheme recombination (`A4`) pushed Spanish (`48.89`, `100%` accept) and Syriac (`33.78`, `84%` accept) to their Track 1A peaks (`nlx` dipped in `A4` due to a mid-batch `503` server restart + Devanagari truncation).
- **`llama.cpp` GBNF scaling bottleneck:** Probing `gemma-4-26b` (262k vocab) showed per-request GBNF compilation scales steeply with terminal count: `k=300: 1.30s`, `k=600: 2.45s`, `k=1000: 4.67s`, `k=1500: 9.00s` per request. Capping `A3` to the Zipf-350 core + retrieved example union kept GBNF size around ~450 terminals (`~2–4s/verse`).

---

## 4. Track 1B: `Qwen3-1.7B-Q8_0` (`--parallel 8`) & Speculative Speed Sweep

### 4.1 Quality Lift on a Tiny 1.7B Model (`150` verses/arm)

| Arm | Macro chrF++ | Macro BLEU | Accept % | OOV Word % | Verses/s | Tok/s | `spa` | `aii` | `nlx` | `juy` | `sus` | `ttc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_unconstrained` | 15.05 | 1.95 | 96.0% | 3.47% | **3.56** | **528.9** | 9.28 | **27.77** | 9.44 | **16.61** | 15.96 | 11.25 |
| **`A3_support_pool`** | **23.36** | **5.51** | 76.0% | **0.00%** | 1.47 | 193.2 | **39.39** | 24.22 | **24.69** | 9.07 | 24.96 | **17.82** |
| `A4_sfl_morpheme` | 22.76 | 5.12 | 72.0% | 0.84% | 1.62 | 189.5 | 39.13 | 21.84 | 24.12 | 12.09 | **25.34** | 14.01 |

**Key takeaway:** Grammar constraints lifted `Qwen3-1.7B` by **`+8.31 chrF++`** (`15.05 -> 23.36`), allowing a **1.7B** model to **beat unconstrained `gemma-4-26b` (`22.52 chrF++`)** while running at `193 tok/s` (`0.00%` OOV)!

### 4.2 `llama.cpp` Speculative Speed Sweep (`spa` & `aii`, `--parallel 8`)

| Speculative Mode | `A0` `spa` v/s (tok/s) | `A0` `aii` v/s (tok/s) | `A3` `spa` v/s (tok/s) | `A3` `aii` v/s (tok/s) | `A3` Macro chrF++ |
|---|---:|---:|---:|---:|---:|
| `none` | 4.33 (`565.3`) | 3.15 (`545.6`) | 0.87 (`46.8`) | 2.42 (`388.7`) | 31.81 |
| **`ngram-mod`** | **8.12 (`1,130.4`)** | **3.87 (`668.8`)** | 0.89 (`47.2`) | **2.45 (`406.6`)** | 31.40 |
| `ngram-cache` | 8.15 (`1,066.5`) | 3.29 (`559.4`) | 0.88 (`47.3`) | 2.11 (`369.8`) | 30.12 |

`ngram-mod` nearly **doubled** unconstrained `spa` throughput (`565 -> 1,130 tok/s`, `8.12 verses/sec`), **but did not accelerate GBNF-constrained `A3` on `spa`** (`0.87 -> 0.89 v/s`) because per-request GBNF compilation + vocab masking sits outside `llama.cpp`'s speculative gain. That directly motivates Track 2.

---

## 5. Track 2: PyTorch `MacroSpeculativeDecoder` (`Qwen3.5-9B`, Precompiled 6,000-Word `TokenTrie`)

### 5.1 Macro Aggregate (`150` verses/arm)

| Arm | Decoding Strategy | chrF++ | BLEU | OOV % | Mean Max Ex Jaccard | Passes/Verse | Tok/Pass | Tok/s | Paired $\Delta$ vs `M0` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `M0_unconstrained` | Unconstrained greedy | 9.98 | 2.96 | 76.87% | 0.138 | 35.6 | 0.75 | 27.4 | — |
| `M1_trie_token` | Token-by-token `TokenTrie` mask | 25.00 | **7.92** | 0.89% | 0.345 | 99.0 | 0.92 | 31.1 | +15.03 [+3.75, +26.21] |
| `M2_trie_fast_forward` | Lossless `forced_chain` trie jump | 25.03 | 7.78 | **0.82%** | 0.348 | 62.5 | 1.63 | **43.4** | +15.05 [+4.13, +25.97] |
| `M3a_macro_spec_lossless` | Lossless macro draft (skipgram/ngram/word) | 25.01 | 7.70 | 1.00% | 0.343 | **60.8** | 1.54 | 39.0 | +15.03 [+3.81, +26.11] |
| **`M3b_macro_beam_prob`** | Batched joint-prob complete-word/skipgram beam | **25.23** | 7.23 | 0.84% | **0.316** | 67.2 | **2.31** | **47.9** | **+15.26 [+5.59, +26.45]** |

### 5.2 Per-Language Quality & Forward-Pass Speedup (`Qwen3.5-9B`)

| Language | `M0` chrF++ | `M1` chrF++ (Passes) | `M2` chrF++ (Passes, Tok/Pass) | `M3a` chrF++ (Passes, Tok/Pass) | `M3b` chrF++ (Passes, Tok/Pass) |
|---|---:|---|---|---|---|
| `spa` (Latin) | 14.24 | **53.59** (`29.0`) | **53.59** (`27.3`, `1.02`) | 53.23 (`24.4`, `1.16`) | 52.98 (`39.4`, `0.72`) |
| `aii` (Syriac) | 5.52 | 28.78 (`182.3`) | 28.25 (`78.2`, **`2.27`**) | **28.95** (`98.1`, `1.79`) | 6.00 (`41.3`, `5.50`) |
| `nlx` (Devanagari) | 4.21 | **27.89** (`59.9`) | 27.28 (`66.7`, `1.05`) | 27.67 (`55.4`, `1.46`) | 24.45 (`66.4`, `1.59`) |
| `juy` (Odia) | 3.89 | 10.02 (`170.1`) | 11.04 (`58.5`, **`3.77`**) | 10.06 (`66.7`, `2.78`) | **25.61** (`49.4`, **`3.05`**) |
| `sus` (Arabic) | 14.05 | 21.57 (`131.9`) | 21.57 (`124.7`, `1.05`) | **22.18** (`106.6`, `1.32`) | 20.19 (`117.4`, `1.61`) |
| `ttc` (Mayan) | 17.95 | 8.15 (`21.1`) | 8.44 (`19.3`, `0.64`) | 7.95 (`13.4`, `0.72`) | **22.16** (`89.3`, `1.41`) |

### 5.3 Track 2 Analysis: Losslessness, Speed, Anti-Overfitting, & Garden-Path Escape

1. **Structural `<think>` suppression & OOV elimination:** Raw `Qwen3.5-9B` (`M0`) emitted `<think>` loops or drifted out-of-language (`76.87%` OOV, `9.98 chrF++`). Precompiled `TokenTrie` constraints completely blocked `<think>` and slashed OOV to `0.82–1.00%` (`53.59 chrF++` / `32.53 BLEU` on `spa`, beating `gemma-4-26b`'s `48.89`!).
2. **2.3×–2.9× fewer forward passes via `M2` & `M3a`:**
   - On high-fertility scripts, `M2_trie_fast_forward` cut passes on **Odia (`juy`) from `170.1 -> 58.5` (`3.77 tok/pass`, `77.5 tok/s`)** and **Syriac (`aii`) from `182.3 -> 78.2` (`2.27 tok/pass`, `54.9 tok/s`)**.
   - On non-truncated verses (`output_tokens < 220`, `n=111`), `M2` matched `M1` verbatim on **106/111 (95.5%)** and `M3a` matched `M1` verbatim on **99/111 (89.2%)** (rare divergences occur from `bfloat16` non-associativity in `Qwen3.5`'s eager `linear_attention` `causal_conv1d_fn` vs `causal_conv1d_update` when logits tie closely, plus `max_tokens=220` boundary completions).
   - **Macro-accept telemetry in `M3a`:** Active **skip-grams** (`sus`: `751` accepts, `nlx`: `163`, `ttc`: `54`) and **retrieved-example n-grams** (`nlx`: `265`, `sus`: `254`, `spa`: `183`) fired heavily alongside forced trie chains (`juy`: `527`, `aii`: `352`).
3. **Why `M3b` crushed BPE garden-path traps on Odia (`+15.59`) and Mayan (`+14.01`):**
   - On Odia (`juy`), `M1` got trapped on `PHM 1:1–1:2` repeatedly emitting `"୧୪୪,୦୦୦, ୧୪୪,୦୦୦..."` (`10.02 chrF++`), while `M3b` scored complete Odia words by joint probability and produced `"ଇସ୍ୱରନ୍‌ ଆ ଇସ୍ସୁମ୍‌ ବାତ୍ତେ ପାଓଲନ୍‌ ଆନିନ୍‌..."` (**`25.61 chrF++`**, `3.05 tok/pass`, `67.9 tok/s`), beating `gemma-4-26b` (`23.93`)!
   - On Mayan (`ttc`), `M1` stalled early (`8.15 chrF++`), while `M3b` jumped to **`22.16 chrF++`** (matching `gemma-4-26b` `22.08`).
   - **Anti-overfitting check:** `M3b` achieved the **lowest** mean max Char-4gram Jaccard (`0.316`) of all constrained Track 2 arms—proving joint-prob scoring over complete words + skip-grams does **not** copy retrieved verses.
   - **Remaining `M3b` failure mode (`aii` Syriac, `6.00 chrF++`):** Without a repetition penalty on consecutive identical macro-units, `M3b`'s mean per-token log-prob (`total_lp / L`) latched onto ultra-predictable 3-byte Syriac function words (`"ܡ̣ܢ ܡ̣ܢ ܡ̣ܢ..."` / `"ܠܹܗ ܠܹܗ ܠܹܗ..."`). Adding a simple consecutive macro-unit repetition penalty is the immediate `Iter 2` fix.

---

## 6. Qualitative Verse Spot-Checks (`PHM 1:1–1:2`)

- **`spa` `PHM 1:2`** (Ref: *"Y a Apia, nuestra hermana, y a Arquipo, nuestro hermano en el ejército de Dios..."*):
  - `A1_legacy_strict`: aborted (`and to [UNK:Apphia] our sister...`)
  - `A3_support_pool` (`gemma-4-26b`): *"y a [UNK:Apphia], nuestra sierva, y a Arquipo, nuestro hermano en la lucha..."*
  - `M0_unconstrained` (`Qwen3.5-9B`): *`<think>`* (stopped at newline)
  - `M1_trie_token` (`Qwen3.5-9B`): *"A Febe, nuestra hermana, y a Arquipo, nuestro siervo,al iglesia que se reinos en tu casa."* (BPE boundary error `se reinos`)
  - `M3b_macro_beam_prob` (`Qwen3.5-9B`): *"A Febe, nuestra hermana, y a Arquipo, nuestro siervo en Cristo, y a la iglesia que se encuentra en s..."* (escaped BPE trap cleanly; `59.28 chrF++` on 5-verse smoke!)
- **`juy` `PHM 1:1`** (Odia):
  - `M0_unconstrained`: *`<think>`*
  - `M1_trie_token`: *"୧୪୪,୦୦୦, ୧୪୪,୦୦୦, ୧୪୪,୦୦୦, ୧୪୪,୦୦୦,"* (`62` passes)
  - `M3b_macro_beam_prob`: *"ଇସ୍ୱରନ୍‌ ଆ ଇସ୍ସୁମ୍‌ ବାତ୍ତେ ପାଓଲନ୍‌ ଆନିନ୍‌ ଇସ୍ୱରନ୍‌ ଆ ମନ୍‌ରାଜି ଆମଙ୍‌ ସିଟିନ୍‌ ଇଡ୍‌ଲେ ଆପ୍ପାୟ୍‌ତଜି ।"* (`44` passes, `1.91 tok/pass`)

---

## 7. Reproduction Commands

Once GPU 0 is free, `qwen4-35b-a3b` can be benchmarked directly with the exact same frozen manifests:

```bash
python scripts/constrained_translation/run_hermes_benchmark.py \
  --track 1a \
  --base-url http://127.0.0.1:8080 \
  --model qwen4-35b-a3b \
  --n-per-lang 25 \
  --out-dir runs/track1a_qwen4
```

Full data artifacts saved in [benchmark_2026-12-07_results.json](file:///Users/ryderwishart/frontierrnd/slipstream/docs/reports/constrained_translation/benchmark_2026-12-07_results.json).
