# Slipstream — Live Multi-Stack Experiment Registry

`slipstream` tracks multiple competing and complementary approaches to **minimizing human effort for low-resource Bible & Scripture translation** while enforcing strict zero-leakage evaluation, open-license corpus hygiene, and explicit **epistemic abstention** (`[UNK:...]` / `[___:...]`) instead of fluent hallucination.

We treat gains as **cumulative**: every iteration builds on the best prior verified baseline, and every older/newer component is periodically tested via leave-one-out ablations so dead weight gets pruned.

---

## Active Stacks

| Stack | Approach & Core Hypothesis | Location | Primary Proof Surface | Latest Verified Headline | Status |
|---|---|---|---|---|---|
| **Stack A: Constrained Few-Shot LLM + Macro Speculator + Stack B Hybrid** | Batched GPU `CompiledTrieGPU` + ragged-KV lossless macro speculation (`M2`, `M3a`, `M3b`) optionally pruned/guided by Stack B term locks & candidates (`H1`, `H2`), deterministic `[UNK:span]`, and `0%` OOV boundary trim | [`constrained_translation/`](constrained_translation/) | 6-lang frozen `english-nt-complete-v1` slice (`spa`, `aii`, `nlx`, `juy`, `sus`, `ttc`), full `PHM` (`n=25`/lang, 150/arm) — [2026-12-08 Hybrid/Fast Report](docs/reports/constrained_translation/hybrid_fast_benchmark_2026-12-08_report.md) | `Qwen2.5-1.5B H2`: `A0 23.94 -> A3a 28.32 ->` **`31.60 chrF++`** (`+3.28` hybrid gain, `0.00% OOV`, **`873 dec tok/s`**, `4.5s/book`, `TermCons 0.811`); `Qwen3-4B H1`: **`30.30 chrF++`** (`277`-word Stack B-pruned trie) | **Active (`Iter 3` + Hybrid)** |
| **Stack B: Hierarchical Shunting Diffusion** | Zero-language-ID discrete masked text diffusion (`~1.8M` params) combining an SFL Skip-Pheme tokenizer, unflattened Contextual Cross-Attention over neighbor verses with continuous time-routing $B(t)$, and `[___:concept]` epistemic abstention | [`shunt_diffusion/`](shunt_diffusion/) | 6 held-out Glottolog families (`ceb`, `quc`, `hun`, `luo`, `arb`, `ena`), held-out books `1JN` & `PHM` at `N_support ∈ {1500, 250}` — [Iter 3 Report](docs/reports/shunt_diffusion/cumulative_iter3_report.md) | `1JN (N=1500)` cumulative `24.27 -> 25.09 -> 25.57 chrF++` (`Win3 -2.24 -> -1.12`); `1JN (N=250)` `15.96 -> 16.33 -> 17.91 chrF++` (`+1.58` over Iter 2) | **Active frontier (`Iter 3`)** |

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
2. **Adaptive Stack B × Stack A Routing (`Iter 4`):**
   - Route automatically between `H1` (Stack B-pruned trie only, best for high-resource/4B models like `spa` where `Qwen3-4B` hits `54.6` without word-order over-anchoring) and `H2` (book glossary + draft vocab, `+5.7..+7.0` on sparse non-Latin scripts on `1.5B`).
   - Add multi-verse pre-tokenization or C/Rust trie stepping in `FastBatchedMacroDecoder` to push `1.5B` end-to-end throughput past `1,500–2,000+ tok/s`.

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
