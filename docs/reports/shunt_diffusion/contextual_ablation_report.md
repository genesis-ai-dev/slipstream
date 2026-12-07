# Head-to-Head Ablation: Pooled Macro (`HierarchicalShuntDiffuser`) vs Contextual Cross-Attention (`ContextualShuntDiffuser`)

- **Pooled Baseline:** `HierarchicalShuntDiffuser` (2,004,772 params, best val loss `3.3952`)
- **Contextual Model:** `ContextualShuntDiffuser` (1,801,151 params, best val loss `3.3850`, device `mps`)
- **Evaluation Runtime:** 308.9s across 6 held-out Glottolog language families (`ceb`, `quc`, `hun`, `luo`, `arb`, `ena`)

## Aggregate Across 6 Unseen Families — `PHM` (`N_support=1500`)

| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 | Max4gJac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled 2A: Micro-only | 13.76 | -47.89 | -9.04 | 0.222 | 0.792 | 0.758 | 22.6% | 0.636 | 0.285 |
| Pooled 2B: Pooled Macro Shunt | 20.11 | -11.84 | -2.65 | 0.397 | 1.048 | 0.617 | 21.0% | 0.687 | 0.442 |
| Pooled 2B+Fast: Pooled + FastIso/FastNat | 19.67 | -11.49 | -2.85 | 0.409 | 1.000 | 0.633 | 21.4% | 0.688 | 0.417 |
| Contextual 2A: Micro-only | 13.97 | -55.61 | -10.90 | 0.167 | 0.932 | 0.762 | 13.5% | 0.623 | 0.270 |
| Contextual 2B: Cross-Attn Shunt | 21.98 | -10.98 | -1.24 | 0.451 | 1.129 | 0.587 | 13.6% | 0.691 | 0.447 |
| Contextual 2B+Fast: Cross-Attn + FastIso/FastNat | 21.79 | -9.40 | -1.35 | 0.451 | 1.116 | 0.587 | 13.4% | 0.690 | 0.447 |

## Aggregate Across 6 Unseen Families — `PHM` (`N_support=250`)

| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 | Max4gJac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled 2A: Micro-only | 7.78 | -37.74 | -12.36 | 0.123 | 0.379 | 0.752 | 55.2% | 0.693 | 0.202 |
| Pooled 2B: Pooled Macro Shunt | 11.98 | -10.68 | -6.37 | 0.326 | 0.986 | 0.624 | 48.3% | 0.755 | 0.242 |
| Pooled 2B+Fast: Pooled + FastIso/FastNat | 12.23 | -10.86 | -6.31 | 0.348 | 0.935 | 0.624 | 48.8% | 0.754 | 0.241 |
| Contextual 2A: Micro-only | 9.82 | -44.18 | -13.67 | 0.145 | 0.627 | 0.738 | 40.1% | 0.725 | 0.200 |
| Contextual 2B: Cross-Attn Shunt | 11.93 | -10.12 | -5.43 | 0.265 | 0.750 | 0.575 | 50.7% | 0.743 | 0.223 |
| Contextual 2B+Fast: Cross-Attn + FastIso/FastNat | 12.26 | -8.24 | -4.71 | 0.325 | 0.784 | 0.573 | 50.3% | 0.747 | 0.223 |

## Aggregate Across 6 Unseen Families — `1JN` (`N_support=1500`)

| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 | Max4gJac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled 2A: Micro-only | 15.15 | -71.88 | -10.92 | 0.141 | 0.955 | 0.807 | 9.8% | 0.590 | 0.312 |
| Pooled 2B: Pooled Macro Shunt | 24.27 | -16.61 | -2.17 | 0.240 | 1.452 | 0.667 | 4.7% | 0.609 | 0.338 |
| Pooled 2B+Fast: Pooled + FastIso/FastNat | 24.31 | -15.97 | -2.24 | 0.256 | 1.446 | 0.671 | 4.8% | 0.608 | 0.338 |
| Contextual 2A: Micro-only | 14.59 | -79.54 | -12.44 | 0.087 | 1.020 | 0.804 | 5.9% | 0.566 | 0.289 |
| Contextual 2B: Cross-Attn Shunt | 25.10 | -13.62 | -1.47 | 0.301 | 1.409 | 0.651 | 4.6% | 0.606 | 0.310 |
| Contextual 2B+Fast: Cross-Attn + FastIso/FastNat | 25.05 | -12.80 | -1.35 | 0.325 | 1.414 | 0.652 | 4.6% | 0.605 | 0.307 |

## Aggregate Across 6 Unseen Families — `1JN` (`N_support=250`)

| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 | Max4gJac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled 2A: Micro-only | 9.43 | -63.69 | -14.49 | 0.060 | 0.785 | 0.787 | 35.7% | 0.637 | 0.220 |
| Pooled 2B: Pooled Macro Shunt | 16.02 | -15.74 | -6.29 | 0.183 | 1.367 | 0.640 | 26.8% | 0.698 | 0.257 |
| Pooled 2B+Fast: Pooled + FastIso/FastNat | 16.06 | -16.02 | -6.17 | 0.176 | 1.339 | 0.641 | 27.1% | 0.697 | 0.247 |
| Contextual 2A: Micro-only | 10.28 | -72.68 | -16.18 | 0.066 | 0.914 | 0.801 | 23.1% | 0.634 | 0.226 |
| Contextual 2B: Cross-Attn Shunt | 16.29 | -15.18 | -5.42 | 0.213 | 1.403 | 0.636 | 27.5% | 0.699 | 0.245 |
| Contextual 2B+Fast: Cross-Attn + FastIso/FastNat | 16.44 | -13.82 | -5.13 | 0.217 | 1.398 | 0.636 | 27.5% | 0.699 | 0.247 |

## Macro Shunt Gain Comparison (`2B - 2A` Across All 6 Families)

| Setting | Arch | ΔchrF++ | ΔFastNat | ΔWin3 | ΔTermCons | ΔLexEnt↓ |
|---|---|---:|---:|---:|---:|---:|
| `PHM` N=1500 | Pooled Macro | +6.34 | +36.06 | +6.39 | +0.175 | +0.256 |
| `PHM` N=1500 | Contextual Cross-Attn | +8.01 | +44.63 | +9.66 | +0.284 | +0.197 |
| `PHM` N=250 | Pooled Macro | +4.20 | +27.06 | +5.98 | +0.203 | +0.608 |
| `PHM` N=250 | Contextual Cross-Attn | +2.10 | +34.06 | +8.24 | +0.120 | +0.123 |
| `1JN` N=1500 | Pooled Macro | +9.12 | +55.27 | +8.74 | +0.100 | +0.497 |
| `1JN` N=1500 | Contextual Cross-Attn | +10.52 | +65.91 | +10.96 | +0.213 | +0.389 |
| `1JN` N=250 | Pooled Macro | +6.59 | +47.96 | +8.20 | +0.123 | +0.582 |
| `1JN` N=250 | Contextual Cross-Attn | +6.01 | +57.50 | +10.76 | +0.147 | +0.489 |

## Per-Language Breakdown — `1JN` (`N_support=1500`): Pooled 2B+Fast vs Contextual 2B+Fast

| ISO | Family | Pooled chrF++ | Ctx chrF++ | ΔchrF++ | Pooled Win3 | Ctx Win3 | Pooled TermCons | Ctx TermCons | Pooled LexEnt↓ | Ctx LexEnt↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ceb` | Austronesian | 34.31 | 35.55 | +1.24 | -1.36 | -0.30 | 0.351 | 0.505 | 1.187 | 1.152 |
| `quc` | Mayan | 19.93 | 20.51 | +0.58 | -9.46 | -6.97 | 0.213 | 0.277 | 1.228 | 1.286 |
| `hun` | Uralic | 18.41 | 18.75 | +0.33 | -1.46 | -1.14 | 0.284 | 0.284 | 1.222 | 1.077 |
| `luo` | Nilotic | 27.06 | 27.89 | +0.83 | -0.47 | 0.22 | 0.379 | 0.389 | 1.240 | 1.190 |
| `arb` | Afro-Asiatic | 21.01 | 21.46 | +0.45 | -0.71 | -0.34 | 0.163 | 0.221 | 1.344 | 1.230 |
| `ena` | Nuclear Trans New Guinea | 25.16 | 26.17 | +1.01 | 0.04 | 0.45 | 0.148 | 0.272 | 2.452 | 2.550 |

## Learned Continuous Time-Routing Bias `B(t)` Schedule (Mean Across Layers & Heads)

| Diffusion Step `t` | `w_disc` (Discourse Affinity) | `w_rel` (Same-Concept Match) | `w_conf` (Unmasked Confidence) | `w_reg` (Book Register Slots) |
|---:|---:|---:|---:|---:|
| 1.0 | +0.386 | +0.456 | +0.436 | +0.421 |
| 0.7 | +0.431 | +0.505 | +0.426 | +0.395 |
| 0.4 | +0.473 | +0.545 | +0.415 | +0.373 |
| 0.1 | +0.509 | +0.575 | +0.403 | +0.355 |
