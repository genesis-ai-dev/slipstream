# Hierarchical Shunting Masked-Diffusion (`shunt-diffusion`)

Prototype testing **SFL-inspired Micro ↔ Macro shunting** via **language-agnostic masked discrete text diffusion** on the open-licensed eBible corpus, evaluated zero-shot across 6 unseen Glottolog language families on **Philemon** and **1 John**.

## Architecture

1. **Zero-Language-ID Support Layer (`shunt_diffusion/align.py`):**
   - Learns sparse bidirectional IBM1 alignments, Zipf/closed-class statistics, target bigram/skip-bigram transitions, and source TF-IDF retrieval strictly from a target language's support set $D_L$.
   - Computes static relational features ($F_{\text{static}} = 12$) and live dynamic features ($F_{\text{dyn}} = 6$, including book-wide recurring-term consensus & conflict) on each shunt step.
2. **Stage 1 Non-Neural Shunting Baseline (`shunt_diffusion/stage1_nonneural.py`):**
   - `1A`: Single-pass verse-only decoding with epistemic `[BLANK]` abstention.
   - `1B`: Iterative 6-round Micro ↔ Macro masked diffusion with book-level term consensus, `FastIso` term-split remasking, and `FastNat` span-flag remasking.
3. **Stage 2 Tiny Neural Shunting Diffuser (`shunt_diffusion/stage2_model.py`):**
   - ~2.0M-parameter `HierarchicalShuntDiffuser` trained episodically on MPS across ~40 open-licensed training languages (disjoint Glottolog families, disjoint books).
   - Alternates **Micro (Slot/Verse Transformer)** ↔ **Macro (Book Transformer with source-discourse bias)** ↔ **Micro Refinement**, predicting candidate pointer distributions + an explicit epistemic `[BLANK]` logit + a learned **Macro Remask Critic**.

## Running (from repo root)

```bash
# Unit tests
python3 -m unittest discover -s tests -p "test_shunt_diffusion.py" -v
python3 -m unittest discover -s tests -p "test_sfl_tokenizer.py" -v

# Cumulative Iter 3 benchmark + leave-one-out component sanity check
python3 scripts/shunt_diffusion/run_cumulative_iter3.py --retrain
```

See [STACKS.md](../STACKS.md) for the live multi-stack experiment ledger and ablation findings.
