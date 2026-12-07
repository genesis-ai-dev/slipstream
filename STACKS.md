# Slipstream — Live Multi-Stack Experiment Registry

`slipstream` tracks multiple competing and complementary approaches to **minimizing human effort for low-resource Bible & Scripture translation** while enforcing strict zero-leakage evaluation, open-license corpus hygiene, and explicit **epistemic abstention** (`[UNK:...]` / `[___:...]`) instead of fluent hallucination.

We treat gains as **cumulative**: every iteration builds on the best prior verified baseline, and every older/newer component is periodically tested via leave-one-out ablations so dead weight gets pruned.

---

## Active Stacks

| Stack | Approach & Core Hypothesis | Location | Primary Proof Surface | Latest Verified Headline | Status |
|---|---|---|---|---|---|
| **Stack A: Constrained Few-Shot LLM** | Grammar-constrained (`XGrammar` EBNF) few-shot LLM decoding over attested target vocabulary with semantic + coverage retrieval, deterministic `[UNK:source_span]`, and exact token-ID provenance audit | [`constrained_translation/`](constrained_translation/) | 6 held-out languages (`mya`, `npi`, `ckb`, `som`, `tpi`, `ton`), 60 held-out units each (`Qwen3.5-9B`, vLLM 0.19) — [2026-07-09 Report](docs/reports/constrained-translation-experiment-2026-07-09.md) | Semantic+Coverage vs Semantic-only: source coverage `25.0% -> 80.0%`, strictly accepted `17.5% -> 41.4%`, raw chrF+ `0.1054 -> 0.2911` (`+0.1857`) | Active baseline |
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
2. **Stack A × Stack B Hybrid Probe:**
   - Use Stack B's chapter term locks & epistemic-gap `[___:concept]` diagnostics to constrain/guide Stack A (`constrained_translation/`) and benchmark constrained LLM vs. pure diffusion on the same 6-language testbed.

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
