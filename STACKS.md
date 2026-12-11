# Slipstream — Live Multi-Stack Experiment Registry

`slipstream` tracks multiple competing and complementary approaches to **minimizing human effort for low-resource Bible & Scripture translation** while enforcing strict zero-leakage evaluation, open-license corpus hygiene, and explicit **epistemic abstention** (`[UNK:...]` / `[___:...]`) instead of fluent hallucination.

We treat gains as **cumulative**: every iteration builds on the best prior verified baseline, and every older/newer component is periodically tested via leave-one-out ablations so dead weight gets pruned.

---

## Active Stacks

| Stack | Approach & Core Hypothesis | Location | Primary Proof Surface | Latest Verified Headline | Status |
|---|---|---|---|---|---|
| **Stack A: Constrained Few-Shot LLM + Macro Speculator + Stack B Hybrid** | Batched GPU `CompiledTrieGPU` + active-row KV compaction + ragged-KV speculation (`M2`, `M3a`) + Stack B (`H1`, `H2`, **Iter 5 `H3_adaptive_v5`**) + **Iter 6 `FastIso`/`FastNat` WASM Bidirectional Shunting (`BiShunt_R2`) & Multi-Candidate Ensemble (`E1..E4`)** | [`constrained_translation/`](constrained_translation/) | 18-lang `english-nt-complete-v1` `PHM` (`450/arm`) + 6-lang Iter 6 WASM Ensemble/BiShunt/Symbolic (`150/arm`) + 8-lang frontier screen — [Iter 6 Report](docs/reports/constrained_translation/iter6_symbolic_bishunt_ensemble_wasm_2026-12-10_report.md) · [Iter 5 Report](docs/reports/constrained_translation/ebible_factory_iter5_2026-12-10_report.md) | **`Pool3 E4_passage_shunted` (`<=1.5B + 1.8M` WASM Ensemble): `34.87 chrF++`** (`+3.46` vs single `1.5B`, `+3.07` vs `B_pure`, **`1.86% OOV`**); **`Pool1 Single-1.5B + B`: `33.87`** (`+2.46`); `BiShunt_R2` lifts `Coder-1.5B` **`+1.37`** (`0.304` Blank F1), `R1-1.5B` **`0.343`** Blank F1; 18-lang **`30.42`** | **Active (`Iter 6` Ensemble + WASM)** |
| **Stack B: Hierarchical Shunting Diffusion** | Zero-language-ID discrete masked text diffusion (`1.65M` pruned for WASM / `1.80M` base) combining SFL Skip-Pheme tokenizer, **5× faster vectorized NumPy IBM1**, Contextual Cross-Attention, `[___:concept]` abstention, and **R2-ready `fp16`/`int8` WASM packs** | [`shunt_diffusion/`](shunt_diffusion/) | 6 held-out Glottolog families (`1JN`/`PHM`) + 6-lang WASM parity (`fp32`/`fp16`/`int8`) + 18-lang `PHM` — [Iter 6 WASM Report](docs/reports/constrained_translation/iter6_symbolic_bishunt_ensemble_wasm_2026-12-10_report.md) · [Iter 3 Report](docs/reports/shunt_diffusion/cumulative_iter3_report.md) | `PHM` **`31.79`** / `1JN` **`34.14`** (`4.7s` cold fit / `0.19s` cached); **pruned `1.65M` WASM parity (`0.3185 fp32` → `0.3190 fp16` `[2.88 MiB gz]` → `0.3173 int8` `[1.56 MiB gz]`)** | **Active frontier (`Iter 3` + WASM Export)** |

---

## Stack B (`shunt_diffusion/`) Cumulative Iteration Ledger

Every Stack B iteration is trained from scratch with **zero language-ID embeddings** on open-licensed eBible corpora (`by-sa`, `by`, `Public Domain`), keeping test language families and test books strictly disjoint.

| Iteration | Architecture & Tokenizer | Params | `1JN N=1500` chrF++ | `1JN N=1500` Win3 | `1JN N=250` chrF++ | `PHM N=1500` chrF++ | Key Takeaway & Report |
|---|---|---:|---:|---:|---:|---:|---|
| **Baseline 1A/1B** | Non-neural IBM1 + Micro/Macro consensus + `FastIso`/`FastNat` | — | 21.12 | -2.95 | 15.88 | 17.54 | Iterative book-level shunting beats verse-only decoding (`20.00 -> 21.12`) — [Benchmark Report](docs/reports/shunt_diffusion/benchmark_report.md) |
| **Iter 1** (`F_DYN=8`) | `T0` Whole-Word + `HierarchicalShuntDiffuser` (`u_pool` pooled macro) | 2,004,772 | 24.27 | -2.24 | 15.96 | 19.58 | Scaled curve (`1x -> 10x`) peaked at `5x` (`26.38 chrF++` on `5x` recipe) — [Scaling Report](docs/reports/shunt_diffusion/scaling_10x_report.md) |
| **Iter 2** | `T0` Whole-Word + `ContextualShuntDiffuser` (unflattened cross-attn + $B(t)$) | 1,801,151 | 25.09 | -1.33 | 16.33 | 21.78 | **-10.2% params, wins 6/6 unseen families**; pure neural `2B` beats Pooled `2B+Fast` — [Contextual Ablation](docs/reports/shunt_diffusion/contextual_ablation_report.md) |
| **Iter 3** (`Cumulative`) | Calibrated `T2` SFL Skip-Pheme (`whole_vocab` + MDL affixes/templates/frames) + Native `ContextualShuntDiffuser` (`max_slots=52`) | 1,803,455 | **25.57** | **-1.12** | **17.91** | **22.10** | Halves OOV (`8.25% -> 4.14%` at `1500`; `18.02% -> 9.46%` at `250`) and wins **6/6 families** over Iter 2 — [Cumulative Iter 3 Report](docs/reports/shunt_diffusion/cumulative_iter3_report.md) |

*(Early uncalibrated tokenizer ablation saved for comparison in [Tokenizer Ablation Report](docs/reports/shunt_diffusion/tokenizer_ablation_report.md).)*

---

## Stack A (`constrained_translation/`) Cumulative Iteration Ledger

Evaluated on the frozen `english-nt-complete-v1` 6-language slice (`spa`, `aii`, `nlx`, `juy`, `sus`, `ttc`, book-disjoint `PHM` `n=25`/lang = 150/arm) — [2026-12-07 Report](docs/reports/constrained_translation/benchmark_2026-12-07_report.md).

| Iteration / Track | Model & Decoding Arm | Macro chrF++ | Accept % | OOV % | Speed / Passes Highlight |
|---|---|---:|---:|---:|---|
| **Iter 1 (Baseline, 2026-07-09)** | `Qwen3.5-9B` vLLM `A1` strict 10-verse + BPE ID audit (`mya..ton`) | 0.136 raw / 0.2911 | 41.4% | — | ~70–77 tok/s sequential; 58.6% hard-fail |
| **Iter 2 — Track 1A (`A0` vs `A1` vs `A3`)** | `gemma-4-26b` (`A0` unconstrained → `A1` strict → `A3` Zipf-350 + example union) | `22.52 -> 12.71 ->` **27.54** | `100 -> 40.7 ->` **76.7%** | `8.18 ->` **0.00%** | `A4` SFL morpheme hit `48.89` (`spa`), `33.78` (`aii`), `22.04` (`ttc`) |
| **Iter 2 — Track 1B (`A0` vs `A3`)** | `Qwen3-1.7B-Q8_0` (`--parallel 8`, `none` / `ngram-mod`) | `15.05 ->` **23.36** | **76.0%** | **0.00%** | 1.7B constrained beats 26B unconstrained (`22.52`); `ngram-mod` hits `1,130 tok/s` (`A0 spa`) |
| **Iter 2 — Track 2 (`M0` → `M1` → `M2` → `M3a` → `M3b`)** | `Qwen3.5-9B` PyTorch precompiled 6k `TokenTrie` + Macro-Speculator | `9.98 -> 25.00 -> 25.03 -> 25.01 ->` **25.23** | **100.0%** | `76.87 ->` **0.82–1.00%** | `M2` cuts passes `99.0 -> 62.5` (`3.77 tok/pass` Odia); `M3b` lifts Odia `10.02 -> 25.61`, Mayan `8.15 -> 22.16` |
| **Iter 3A — Batched GPU + Stack B Hybrid** | `Qwen2.5-1.5B-Instruct` (`B=25`, `A_M0..A_M3b`, `H1`, `H2`) | `23.94 -> 28.26 -> 28.32 -> H1 29.00 ->` **`H2 31.60`** | **100.0%** | `30.00 ->` **0.00%** | **`872.8 dec tok/s`** (`1,155 tok/s` `sus`, `4.5s/book`); `H2` adds **`+3.28` CI `[+1.57, +5.03]`** over `A_M3a` (`aii +5.71`, `nlx +6.26`, `sus +6.95`); `277`-word pruned trie — [2026-12-08 Report](docs/reports/constrained_translation/hybrid_fast_benchmark_2026-12-08_report.md) |
| **Iter 3B — Batched GPU + Stack B Hybrid** | `Qwen3-4B` (`B=9`, `A_M0..A_M3b`, `H1`, `H2`) | `16.22 -> 29.44 -> 29.39 ->` **`H1 30.30`** (`H2 27.17`) | **100.0%** | `68.59 ->` **0.00%** | Constraint cuts `Qwen3-4B` English chatter (`+13.22`); `H1` pruned trie (`277` words) leads `4B` (`ttc +10.95`); `H2` lifts `TermCons` `0.779 ->` **`0.878`** |
| **Reference: Pure Stack B (`B_pure`)** | Stack B `Iter 3` (`ContextualShuntDiffuser`, `1.80M`) | **31.83** | — | 18.29% (`70.9% juy`) | **`0.97s/book` neural infer** (`24.5s` one-time fit); **`TermCons 0.890`**, `BLEU 4.91` (vs `1.5B H2 6.66` / `4B A_M1 8.64`) |
| **Iter 4A — Unified Hybrid (`PHM`, `150 vv`)** | `Qwen2.5-1.5B` + KV compaction + Vectorized/Cached Stack B (`H1` / `H2_lite` / `H2` / `H3_adaptive` / `H3_epistemic`) | `28.32 -> H1 29.00 ->` **`H3_adaptive 30.92`** (`H2_lite 26.95`) | **100.0%** | **0.00%** | **`963.3 dec tok/s`** (`1,217 tok/s` `sus`, `4.20s/book`); `+2.60` vs `A_M3a` CI `[+0.74, +4.41]`; cold fit `24.5s -> 4.7s` / cached `0.19s` — [Iter 4 Report](docs/reports/constrained_translation/iter4_unified_hybrid_2026-12-10_report.md) |
| **Iter 4B — Unified Hybrid (`PHM`, `150 vv`)** | `Qwen3-4B` (`B=9`) + KV compaction + Stack B (`H1` / `H2_lite` / `H2` / `H3_epistemic`) | `29.38 ->` **`H1 30.33`** (`H2 27.36`, `H2_lite 26.60`, `H3_ep 25.52`) | **100.0%** | **0.00%** | `H1` beats `H2_lite` (`+3.73`); `H3_epistemic` achieves **`0.390` Blank F1** (`0.743 sus`, `0.500 spa`) |
| **Iter 4C — Multi-Chapter Scale (`1JN`, `630 vv`)** | `Qwen2.5-1.5B` (`B=35`, all 105 vv × 6 langs) `B_pure` vs `A_M3a` vs `H3_adaptive` vs `H3_epistemic` | `A_M3a 25.27 ->` **`H3_adapt 30.25`** / **`H3_ep 30.40`** (`B_pure 34.14`) | **100.0%** | **0.00%** (`B 14.9%`) | **`+4.99/+5.13`** CI `[+4.06, +6.03]` (`aii +10.8`, `nlx +10.0`, `sus +8.6`); **`856 dec tok/s`** (`20.5s` per 105-vv book); `TermCons 0.743 -> 0.831` |
| **Iter 5A — Factory Track 1 (`8-lang` `600v` vs Frontier)** | `B_pure_600`, `1.5B`, `4B`, & live `Qwen4-35B-A3B` (`k=10` `N=24` / `0-3-10` `N=40`) | `1.5B H3_ep 21.28` / `H3_ad 21.12` (vs `Qwen9B 18.79`); `Qwen4 26.63 ->` **`27.53`** | **100.0%** (`qwen4 100% k=10`) | **0.00%** (`qwen4 28.8->24.1%`) | `1.5B` **`+4.94`** vs `A_M3a` (`p=0.0019`) beats `Qwen 3.5 9B` on 600v; `Qwen4+StackB` **`+8.74`** vs `Qwen 3.5 9B` (`p=0.0094`) — [Iter 5 Factory Report](docs/reports/constrained_translation/ebible_factory_iter5_2026-12-10_report.md) |
| **Iter 5B — Factory Track 2 (`18-lang` Full Panel `PHM`)** | Full `english-nt-complete-v1` (`3` high + `15` sparse, `450 vv`): `B_pure`, `1.5B`, `4B` + Iter 5 `H1`/`H2` router | **`1.5B H3_adapt 30.42`** (`H3_ep 30.12`, `H2 30.06`, `4B H1 30.05`, `B 25.18`) | **100.0%** (`4B H3_ep` 37 fail) | **0.00%** (`B 9.4%`) | **`+2.30`** vs `A_M3a` CI `[+1.02, +3.61]` (`p=0.0005`); sparse-15 **`28.12`** (`+2.27`); **`14/18` oracle hits** (`0.336` regret); `4B H3_ep 0.534` Blank F1 |
| **Iter 6 — Symbolic + `BiShunt` + WASM Ensemble (`PHM`)** | `Qwen2.5-1.5B`, `Coder-1.5B`, `R1-1.5B`, `Math-1.5B`, `Qwen3-0.6B` + live `FastIso`/`FastNat` `BiShunt_R2` & `E1..E4` + Stack B WASM parity | `Single1.5B`: **`31.41`** → `Pool1`: **`33.87`** → **`Pool3 E4`: `34.87`** (`Coder`: `29.60`, `0.6B`: `28.04`, `Math`: `7.75`) | **100.0%** | **1.86%** (`Pool3 E4`) | **`Pool3 E4` `+3.46`** vs `1.5B`, **`+3.07`** vs `B_pure` (`sus 36.57`, `aii 34.13`, `spa 52.54`); `Coder` `BiShunt` **`+1.37`**, `R1` **`0.343`** Blank F1; Stack B `int8` **`1.56 MiB gz`** (`0.3173` parity) — [Iter 6 Report](docs/reports/constrained_translation/iter6_symbolic_bishunt_ensemble_wasm_2026-12-10_report.md) |

---

## Stack B Component Weight Sanity-Check (`Iter 3` Leave-One-Out on `1JN`)

Measured by turning off each component inside [the Iter 3 checkpoint](docs/reports/shunt_diffusion/cumulative_iter3_report.md):

| Component | Role in Stack B | Effect When Disabled (`1JN N=1500` / `N=250`) | Verdict |
|---|---|---|---|
| **3-Layer Macro Cross-Attn + Diffusion Schedule** (`ContextualShuntBlock`) | Iterative bidirectional contextual decoding | **`-9.40` / `-7.20 chrF++`**; `FastNat` crashes `-12.68 -> -68.07` | **Pulling massive weight** |
| **Unflattened Top-4 Neighbor Verse Slots** (`z_nbr`) | Slot-level cross-attention across top-4 discourse/local verses | **`-0.83` / `-1.45 chrF++`**; `OOV Blank F1` drops `-0.102` / `-0.083` | **Pulling strong weight** |
| **Calibrated SFL Skip-Pheme Tokenizer** (`whole_vocab` + `T2`) | Keeps frequent stems whole while splitting rare/OOV stems & affixes | `Iter 3` vs `Iter 2`: **`+0.48` / `+1.58 chrF++`**, cuts `Blank%` `27.4% -> 9.7%` | **Pulling strong weight** (minor `FastNat` morpheme-stitch dip) |
| **Epistemic Abstention Head** (`blank_head`) | Predicts `[___:concept]` on ungrounded slots | Achieves **`0.669`** (`N=1500`) and **`0.730`** (`N=250`) `OOV Blank F1` | **Pulling strong weight** |
| **Iterative Remask Critic** (`remask_head`) | Unmasks low-confidence / inconsistent committed slots across rounds | **`-0.03` / `-0.51 chrF++`**; `FastNat -2.09` at `N=250` | **Conditional weight** (helps scarce `N=250`) |
| **External `FastIso`/`FastNat` Bridge** (`score_fast.mjs`) | Forced remasking on external WASM term-splits & loops | `+0.11` / `+0.08 chrF++` when off; small `TermCons` edge (`0.260` vs `0.252`) | **Mostly superseded inside diffusion** (keep as auditor/LLM signal) |
| **Same-Concept Bias `w_rel`** (`slot_src_ids`) | Scalar attention bias when slots share aligned source token | `+0.11` / `+0.06 chrF++` when off (`TermCons` also rises slightly) | **Noisy on `T2` subwords — fix or drop** |
| **4 Learned Book Register Slots** (`reg_queries`) | Perceiver-style 4-vector global summary in Context Bank | **`+0.18` / `+0.25 chrF++` improvement when removed** | **Dead / harmful pooling weight — PRUNE NEXT** |

---

## Next Planned Experiments

1. **Stack B `Iter 4` (Prune + Grounded Spine Exemplars):**
   - Remove the 4 Book Register Slots (`reg_queries`) proven redundant/harmful above.
   - Restrict `slot_src_ids` concept-matching to content stems only (eliminate affix noise in `w_rel`).
   - Add **retrieved Lane-1 support-pair exemplar slots** (`source + target` pairs from $D_L$) directly into the unflattened cross-attention Context Bank.
2. **Stack A × Stack B `Iter 7` (Aquilla R2/WASM Crate + Full 18-Lang Ensemble Confirmation):**
   - Port `SFLTokenizer`, vectorized `SupportModel`/`build_book_episode`, and 12-layer `ContextualShuntDiffuser.forward()` (`int8` = 1.56 MiB gz) into a tiny ~300–400 KB Rust `shunt-wasm` crate alongside `fast_iso_wasm` + `fastnat_wasm`, and wire the `preDraft` + OOV-escalation hook into Aquilla `auth-worker/src/lib/contextual/pipeline.ts` (`runSpan`) + `bkp/pack-loader.ts` R2 pack loader.
   - Run `Pool1`/`Pool3` (`E4_passage_shunted`) across all **18 `english-nt-complete-v1` languages** (`450 vv`) and `1JN` multi-chapter books, plus evaluate safe morphological affix backoff under 600-verse scarcity.

---

## Live Operating Protocol

1. **Register every stack here** with its exact hypotheses, invariants, and test surface.
2. **Make improvements cumulative**: new iterations (`Iter N+1`) start from the winning configuration of `Iter N`, tracked with immutable report snapshots under `docs/reports/`.
3. **Run periodic leave-one-out sanity checks**: whenever adding components, re-verify older and newer modules still pull their weight — prune components whose ablation delta is consistently zero or negative.
4. **Never leak benchmarks or commit heavy artifacts**: keep checkpoints (`*.pt`), pickled episode caches (`*.pkl`), and raw corpora out of git (enforced by `.gitignore`).

### Running Stack B Checks Locally

```bash
# Unit & architecture sanity tests (tokenizer + ContextualShuntDiffuser)
python3 -m unittest discover -s tests -p "test_sfl_tokenizer.py" -v
python3 -m unittest discover -s tests -p "test_shunt_diffusion.py" -v

# Existing Stack A / toolkit tests
pytest -m "not smoke"
```
