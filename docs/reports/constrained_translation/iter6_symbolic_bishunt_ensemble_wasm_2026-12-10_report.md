# Iter 6 Exploration & Benchmark Report: Tiny Symbolic Models, Bidirectional Passage ↔ Verse Shunting, WASM Ensembling, & Aquilla R2/WASM Autopilot Blueprint

> **Transparent AI Framing (Project Rosetta Guardrail 1):** Every generated draft evaluated here is an **Open AI First-Draft Starter Kit (CC0 1.0)** intended to serve and accelerate human translators — never a replacement for human translation or community checking.
> **Zero-Leakage & Non-Cloning Protocol:** All `PHM` runs exclude `PHM`, `1JN`, and normalized source equivalents from support pools, IBM1 alignments, Stack B planning (`use_gold_lengths=False`), Stack A tries, and live `FastIso`/`FastNat` WASM indices. Corpus non-cloning checks (`support_char4_jaccard`) remained low (`0.29–0.54`, well below verbatim limits).

**Immutable Result Artifacts:**
- Benchmark JSON: [iter6_symbolic_bishunt_ensemble_2026-12-10_results.json](iter6_symbolic_bishunt_ensemble_2026-12-10_results.json)
- Stack B WASM Parity JSON: [iter6_wasm_export_parity_2026-12-10_results.json](iter6_wasm_export_parity_2026-12-10_results.json)

---

## Executive Takeaways

1. **Pure `<=1.5B` + `1.8M` Ensemble Surges to `34.87 chrF++` (`+3.46` Over Single `1.5B`, `+3.07` Over `B_pure`):**
   - Combining diverse tiny constrained decoders (`B_pure` 1.8M + `Qwen2.5-1.5B` + `Qwen2.5-Coder-1.5B` + `DeepSeek-R1-Distill-Qwen-1.5B` + `Qwen3-0.6B`) with **live `FastIso` + `FastNat` Rust→WASM scoring, LCS lattice stitching, and 2-pass passage coordinate ascent** (`Pool3 E4_passage_shunted`) reaches **`34.87 chrF++`** (`8.74 BLEU`, `0.812 TermCons`, `1.86% OOV`), beating best single `1.5B` (`31.41`) by **`+3.46 chrF++`** (`95% CI [+2.22, +4.69]`) and `B_pure` (`31.79`) by **`+3.07 chrF++`** (`95% CI [+1.63, +4.52]`).
   - Even **Single `1.5B` (`H1`, `H2`, `BiShunt_R2`) + `1.8M B_pure` (`Pool1 E3_joint_iso_nat`)** jumps to **`33.87 chrF++`** (**`+2.46`**, `CI [+1.29, +3.56]` over single `H3_adaptive_v5_1.5B`) with ZERO extra LLMs!
   - `FastIso` + `FastNat` **automatically filtered out collapsed `Qwen2.5-Math-1.5B`** outputs in `Pool3` (`34.87` vs clean `Pool4 = 34.75`).

2. **Bidirectional Passage ↔ Verse Shunting (`BiShunt_R2`) Consistently Upgrades Passage Health Across All 5 Models:**
   - Auditing Round 1 drafts with `FastIso.scanPassageDrift` (term splits + `W1+W3` shunted scores + `boundaryShiftIndices` exclusion) + `FastNat.localizeSpans`, then selectively re-decoding only flagged verses with upgraded term locks and missing concepts, improved **`FastIso meanVerseIso` and `meanWin3Iso` on 5/5 models**:
     - `Qwen2.5-Coder-1.5B`: **`+1.37 chrF++`** (`95% CI [+0.66, +2.16]`, `28.23 -> 29.60`; `aii +3.54`, `sus +2.10`, `isoTC 0.303 -> 0.332`).
     - `DeepSeek-R1-1.5B`: **`+0.78 chrF++`** (`24.99 -> 25.77`, `nlx +4.61`, `juy +0.96`).
     - `Qwen3-0.6B`: **`+0.62 chrF++`** (`27.42 -> 28.04`, **`+1.92`** over `A_M3a`, `CI [+0.03, +3.82]`; `spa +1.25`, `nlx +1.43`, `isoTC 0.362 -> 0.391`).

3. **Symbolic / Code / Reasoning Tiny Models (`0.6B–1.78B`) Excel at Epistemic Placeholder Logic & Complementary Diversity:**
   - While **`Qwen2.5-1.5B-Instruct`** stays #1 overall (`31.41 H3_adaptive_v5`), **`Qwen2.5-Coder-1.5B`** reaches **`29.60`** (`BiShunt_R2`) — **beating `1.5B-Instruct` on Devanagari (`nlx 29.4` vs `27.1`) and Mayan (`ttc H1 30.86`)**, and delivering **7.3× higher epistemic OOV Blank F1 (`0.304` vs `0.042`)**!
   - **`DeepSeek-R1-Distill-Qwen-1.5B`** leads all `<=1.8B` LLMs on **epistemic OOV Blank F1 (`0.343`, `0.556` precision — 8.2× higher than `1.5B-Instruct`)** and sees **`+6.25 chrF++`** from `H3_adaptive_v5` pruning (`18.75 -> 24.99`).
   - Tiny **`Qwen3-0.6B` (`0.60B`)** reaches **`28.04 chrF++`** with `BiShunt_R2` (`~523–569 dec tok/s`), contributing **20/150 direct selections** in `Pool3`.
   - Conversely, **`Qwen2.5-Math-1.5B-Instruct` collapses (`5.95–8.36 chrF++`)** on non-Latin scripts (`sus ~1.0`, `aii ~5.7`), showing pure math SFT erodes multilingual character priors whereas **code & R1-distill** preserve symbolic/structural discipline.

4. **Pruned Stack B (`1.65M`) Packages to `1.56 MiB` (int8 gz) / `2.88 MiB` (fp16 gz) With Full Parity:**
   - Stripping redundant `reg_*` tensors (`1,803,455 -> 1,653,695` params) matches `fp32` across all 6 `PHM` languages (`fp32 0.3185` vs **`fp16 0.3190`** vs **`int8 0.3173`**; `TermCons 0.893`; `OOV Blank F1 0.4367`). Together with **`FastNat` WASM (`428 KB`)** and **`FastIso` WASM (`673 KB`)**, the entire Stack B + diagnostics bundle is **~3.1–4.7 MiB**, ready for R2 + Cloudflare Workers / Aquilla Autopilot!

---

## 1. Track A — Tiny Symbolic / Math / Code / Reasoning Models (`PHM`, `6 × 25 = 150` Verses)

Evaluated cleanly on frozen `english-nt-complete-v1` `PHM` (`spa`, `aii`, `nlx`, `juy`, `sus`, `ttc`) with `FastBatchedMacroDecoder` (`B=24` on RTX 4090 `cuda:0`) and identical `ExampleSelector` + Stack B Iter 3 plans (`B_pure = 31.79 chrF++`, `BLEU 4.96`, `TermCons 0.893`, `OOV 18.4%`, `epF1 0.4342`).

| Model | Params | `A_M3a` | `H1` | `H2` | **`H3_adapt_v5`** | `BiShunt_R2` | `H3_epistemic` (`Blank F1` / `Prec`) | `v5 - A_M3a` `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`Qwen2.5-1.5B-Instruct`** | 1.54B | 28.27 | 28.94 | 30.79 | **31.41** | 31.33 | 31.45 (`0.042` / `0.050`) | **+3.14** `[+1.56, +4.74]` |
| **`Qwen2.5-Coder-1.5B-Instruct`** | 1.54B | 28.90 | 28.22 | 27.43 | 28.23 | **29.60** | 27.77 (`0.304` / `0.512`) | −0.67 `[-2.67, +1.33]` *(BiShunt **+1.37**)* |
| **`Qwen3-0.6B`** | 0.60B | 26.12 | 26.68 | 27.27 | 27.42 | **28.04** | 26.75 (`0.224` / `0.350`) | +1.30 `[-0.43, +3.17]` *(BiShunt vs M3a **+1.92**)* |
| **`DeepSeek-R1-Distill-Qwen-1.5B`** | 1.78B | 18.75 | 23.73 | 24.67 | 24.99 | **25.77** | 20.00 (**`0.343`** / **`0.556`**) | **+6.25** `[+3.93, +8.60]` |
| **`Qwen2.5-Math-1.5B-Instruct`** | 1.54B | 5.95 | 7.14 | **8.36** | 7.75 | 7.86 | 7.81 (`0.194` / `0.320`) | +1.81 `[+0.79, +2.97]` *(non-Latin collapse)* |
| *Reference: Stack B Iter 3 (`B_pure`)* | *1.80M* | — | — | — | **31.79** | — | *(in `B_pure` **0.434** / `0.615`)* | — |

### Cross-Model `H3_adaptive_v5` Per-Language & Epistemic Takeaways
- **Where code/0.6B/R1 win:** `Qwen2.5-Coder-1.5B` reaches `51.52` on `spa` (`A_M3a`), `30.86` on `ttc` (`H1`), `29.37` on `nlx` (`BiShunt_R2`), and `31.43` on `sus` (`BiShunt_R2`). `Qwen3-0.6B` hits `28.67` on `aii` (`BiShunt_R2`) and `28.22` on `nlx` (`BiShunt_R2`) at **600M parameters**.
- **Symbolic & Reasoning Models Follow Placeholder Discipline:** `DeepSeek-R1-1.5B` (`0.343` Blank F1, `0.556` prec) and `Coder-1.5B` (`0.304` Blank F1, `0.512` prec) respect `[___:concept]` epistemic abstention tokens far more faithfully than generic `Qwen2.5-1.5B-Instruct` (`0.042`).

---

## 2. Track B — Bidirectional Passage ↔ Verse Shunting (`BiShunt_R2` via `FastIso` + `FastNat` WASM)

Implemented in [bidirectional_shunt.py](../../../constrained_translation/bidirectional_shunt.py) calling [score_fast.mjs](../../shunt_diffusion/score_fast.mjs) via [fast_bridge.py](../../../shunt_diffusion/fast_bridge.py):
- **Up-shunt:** `FastIso.scanPassageDrift` + `FastIso.localizeSpans` + `FastNat.localizeSpans` audit Round 1 book drafts (`~48–52%` flagged after removing harmless `boundaryShiftIndices`).
- **Down-shunt + Monotonic Guard:** Flagged verses receive upgraded consensus term locks (`priority=250.0`), missing concepts, and verified preceding sibling context, re-decode with `FastBatchedMacroDecoder`, and are accepted **only when `FastIso.residual + 0.5 * FastNat.total` improves without repeat loops or alien script**.

| Model | Flagged / 150 | Accepted | `FastIso` Verse Iso (R1 → R2) | `FastIso` Win3 (R1 → R2) | `FastIso` TermCons (R1 → R2) | chrF++ Δ (`BiShunt_R2 - v5`) `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` | 72 | 31 | `-3.248 →` **`-2.796`** | `-4.025 →` **`-3.629`** | `0.296 → 0.289` | `-0.08` `[-0.77, +0.60]` *(+3.06 vs M3a)* |
| `Qwen2.5-Coder-1.5B` | 73 | 30 | `-3.851 →` **`-3.183`** | `-4.527 →` **`-3.858`** | `0.303 →` **`0.332`** | **+1.37** `[+0.66, +2.16]` |
| `DeepSeek-R1-1.5B` | 78 | 39 | `-4.298 →` **`-3.427`** | `-5.866 →` **`-4.593`** | `0.228 → 0.227` | **+0.78** `[-0.39, +2.15]` *(+7.02 vs M3a)* |
| `Qwen3-0.6B` | 78 | 41 | `-4.185 →` **`-3.320`** | `-5.247 →` **`-3.908`** | `0.362 →` **`0.391`** | **+0.62** `[-0.07, +1.29]` *(+1.92 vs M3a)* |
| `Qwen2.5-Math-1.5B` | 78 | 29 | `-7.637 →` **`-7.250`** | `-12.925 →` **`-12.486`** | `0.007 → 0.015` | `+0.11` `[-0.57, +0.68]` |

---

## 3. Track C — Multi-Candidate & Multi-Model WASM Ensembling (`E1..E4`)

Every ensemble uses strictly zero-leakage WASM `FastIso` + `FastNat` scoring + pairwise MBR:
- **`E1_iso_mbr`:** `FastIso.pickBest(stitch=False, glossarySwap=False)`
- **`E2_iso_stitch`:** `FastIso.pickBest(stitch=True, glossarySwap=True)` (CPU multi-draft LCS lattice stitching + Doppler-foreign glossary swaps)
- **`E3_joint_iso_nat`:** Joint `0.50*z(Iso.residual) + 0.25*z(Nat.total) + 0.25*z(MBR)` with loop & alien-script veto over candidates + `E2_stitch`
- **`E4_passage_shunted`:** 2-pass passage coordinate ascent adding `0.35 * TermLockAgree(Y_{-v}) + 0.25 * z(W=3 ShuntedIso)`

| Pool & Members | `E1_iso_mbr` | `E2_iso_stitch` | `E3_joint_iso_nat` | **`E4_passage_shunted`** | `E4` BLEU / TermCons / OOV | `Best - 1.5B_v5` `[95% CI]` | `Best - B_pure` `[95% CI]` |
|---|---:|---:|---:|---:|---|---:|---:|
| **`Pool1_Single1.5B_Plus_B`** (`B_pure`, `1.5B H1/H2/BiShunt`) | 32.33 | 32.82 | **33.87** | 33.70 | `7.90 / 0.807 / 2.38%` | **+2.46** `[+1.29, +3.56]` | **+2.08** `[+0.56, +3.53]` |
| **`Pool2_MultiModel_V5_Plus_B`** (`B_pure` + 5× `H3_adapt_v5`) | 33.29 | **33.44** | 32.63 | 32.61 | `8.34 / 0.857 / 5.58%` | **+2.03** `[+0.81, +3.31]` | **+1.65** `[+0.44, +2.97]` |
| **`Pool4_Clean_Diverse_Plus_B`** (4 clean models `H1/H2/Bi` + `B`) | 33.47 | 34.35 | 34.39 | **34.75** | `8.50 / 0.814 / 1.96%` | **+3.34** `[+2.08, +4.54]` | **+2.95** `[+1.48, +4.35]` |
| **`Pool3_Rich_All_BiShunt`** (all 5 models `H1/H2/Bi` + `B`) | 33.48 | 34.34 | 34.71 | **34.87** | **`8.74`** / `0.812` / **`1.86%`** | **+3.46** `[+2.22, +4.69]` | **+3.07** `[+1.63, +4.52]` |

### Per-Language Winners in `Pool3_Rich_All_BiShunt` (`E4_passage_shunted = 34.87`)
- **`spa = 52.54`** (`E3 = 52.75`), **`sus = 36.57`** (+2.61 over BOTH `B_pure 33.96` & `1.5B H2 33.96`!), **`aii = 34.13`** (+3.02 over `B_pure 31.11`!), **`ttc = 32.71`** (+1.88 over `B_pure 30.83`!), **`nlx = 30.46`** (`Pool4 E3 = 31.55`), **`juy = 22.79`** (`Pool4 E4 = 23.04`).
- `E2_stitch` CPU lattice-stitched hybrids were selected **`60 / 150` times (40.0%)** in `Pool3`, alongside direct picks from `Coder-1.5B` (24), `Qwen2.5-1.5B` (25), `Qwen3-0.6B` (20), `DeepSeek-R1-1.5B` (12+), and `B_pure` (7).

---

## 4. Track D — Pruned Stack B WASM/R2 Export & Aquilla Autopilot Integration Architecture

### A. Exported Bundle Size & Exact 6-Language Parity ([export_wasm_weights.py](../../shunt_diffusion/export_wasm_weights.py))
Stripping the 11 redundant `reg_*` tensors (`149,760` params) leaves **`1,653,695` parameters** with pure explicit GEMM + LayerNorm + TopK + Softmax/Sigmoid ops (no custom CUDA/SDPA ops, no PyTorch dependency when lowered to Rust WASM):

| Precision | Params | Raw Size | Gzipped (R2 Transfer) | Max Step-0 Prob Δ | 6-Lang Macro chrF++ | TermCons | OOV Blank F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`fp32`** | 1,653,695 | 6.31 MiB | 5.83 MiB | — | `0.3185` (`31.85`) | `0.8930` | `0.4367` |
| **`fp16`** | 1,653,695 | **3.15 MiB** | **2.88 MiB** | `2.51e-4` | **`0.3190`** (`31.90`) | `0.8930` | `0.4367` |
| **`int8` (per-row 2D + fp16 1D)** | 1,653,695 | **1.61 MiB** | **1.56 MiB** | `6.45e-3` | **`0.3173`** (`31.73`) | **`0.8933`** | `0.4367` |

Combined with the already-built **`fastnat_wasm_bg.wasm` (`428 KB`)** and **`fast_iso_wasm_bg.wasm` (`673 KB`)**, the entire Stack B neural weights + SFL/IBM1 + `FastIso` + `FastNat` engine is only **~3.1 MiB (int8) to ~4.7 MiB (fp16)**.

### B. Concrete Integration Into Aquilla Autopilot + OOV Escalation
Inspection of `/Users/ryderwishart/frontierrnd/aquilla` identifies two clean integration seams:

1. **Hard Cloudflare Platform Constraint:**
   - **Workers cannot dynamically compile/instantiate `.wasm` bytes fetched from R2** (`disallow-code-generation-from-strings` in V8 isolates; 25 MiB static asset cap, 10 MiB compressed Worker limit, 128 MiB isolate RAM).
   - **Solution for `auth-worker` Autopilot (Recommended):** Bundle a tiny static Rust→WASM engine (`fastnat_wasm` 428 KB + `fast_iso_wasm` 673 KB + `shunt_core_wasm` ~300–400 KB implementing `ContextualShuntDiffuser.forward()` + `SFLTokenizer` + `SupportModel`) at deploy time, and dynamically fetch **per-language R2 data/weight packs** (`shunt_iter3_pruned_int8.bin` + precomputed `SFL`/`IBM1` pack) via the exact `auth-worker/src/lib/bkp/pack-loader.ts` pattern (`env.SNAPSHOTS` / R2 HTTPS + `caches.default` 7-day cache + bounded isolate LRU <= 16–32 MiB).
2. **Exact Hook Inside Aquilla Contextual Autopilot (`auth-worker/src/lib/contextual/`):**
   - Load the R2 WASM pack once per run inside `selfTickLoop` (`auth-worker/src/routes/contextual.ts`, alongside `makeBibleTickDeps`) and pass it into `runOneTick` (`auth-worker/src/lib/contextual/tick.ts`).
   - Add an optional pure `preDraft` callback on `RunSpanDeps` inside `runSpan` (`auth-worker/src/lib/contextual/pipeline.ts`) **before `construeScene` / `performSpan`**:
     1. Score & auto-draft the 8–12 cell span in WASM (Stack B `int8` + `FastIso` + `FastNat`, zero paid LLM units).
     2. **Cells passing `0` OOV / `[___:concept]` blanks + `FastIso.conformalP` / `FastNat.conformalP` thresholds:** skip `performSpan` (and skip `construeScene` + 3-verifier panel when the whole span is clean!), flow straight through deterministic `deps.lint` + `deps.stage` (tagged `promptVersion: "shunt-wasm-v1"`).
     3. **Cells with massive OOV (`[___:concept]` blanks, low `support.ts` coverage, or `FastIso.missingTerms` / Doppler foreign flags):** escalate cleanly into Aquilla's existing `construeScene` → frontier LLM (`performSpan`) → research/Bible facts orchestrator, injecting Stack B's `book_term_locks`, `[___:concept]` gap markers, and `FastIso` missing terms directly into the LLM prompt so paid models research and infer *only* what the approved corpus lacks — then feed accepted LLM repairs back into the incremental language support pool!
3. **Browser / Tauri Offline Seam (for WebGPU/ONNX or Dynamic WASM from R2):**
   - Mirror `src/lib/audio/mms-worker.ts` (browser `Cache API` + R2 CORS fetch + Web Worker `wasm`/`webgpu`) as a new `src/lib/completion/wasm-draft-worker.ts` hooked into `src/lib/completion/completion-service.ts` / `batch-completion.ts` behind a flag in `src/lib/features/flags.ts`.
