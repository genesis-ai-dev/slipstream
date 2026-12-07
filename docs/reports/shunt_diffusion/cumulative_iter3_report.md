# Cumulative Iteration 3 Report: Calibrated SFL Skip-Pheme + Native Contextual Cross-Attention

- **Iter 1 (T0 + Pooled Macro):** `HierarchicalShuntDiffuser` (2,004,772 params, best val loss `3.3952`)
- **Iter 2 (T0 + Contextual Cross-Attn):** `ContextualShuntDiffuser` (1,801,151 params, best val loss `3.3850`)
- **Iter 3 (Calibrated T2 SFL Skip-Pheme + Native Ctx):** `ContextualShuntDiffuser` (1,803,455 params, `max_slots=52`, best val loss `3.5686`, device `mps`)
- **Evaluation Runtime:** 749.1s across 6 unseen Glottolog families (`ceb`, `quc`, `hun`, `luo`, `arb`, `ena`)

## 1. Intrinsic Tokenizer Health (`1JN`, 6 Unseen Families)

| Support | Tokenizer | OOV Rate↓ | Pool Cov (C=48)↑ | Avg Len | RoundTrip |
|---:|---|---:|---:|---:|---:|
| 1500 | T0: Whole-Word | 8.25% | 61.5% | 24.7 | 100.0% |
| 1500 | T2: Calibrated SFL Skip-Pheme | 4.14% | 57.7% | 27.7 | 100.0% |
| 250 | T0: Whole-Word | 18.02% | 53.4% | 24.7 | 100.0% |
| 250 | T2: Calibrated SFL Skip-Pheme | 9.46% | 52.3% | 30.5 | 100.0% |

## 2. Cumulative Progression (`1JN`, `N_support=1500`)

| Stage | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Iter 1: Whole-Word (T0) + Pooled Macro | 24.27 | -15.75 | -2.24 | 0.256 | 1.450 | 0.671 | 4.8% | 0.608 |
| Iter 2: Whole-Word (T0) + Contextual Cross-Attn | 25.09 | -12.53 | -1.33 | 0.307 | 1.403 | 0.651 | 4.6% | 0.605 |
| Iter 3a: Calibrated SFL (T2) + T0 Ctx (Zero-Shot) | 25.00 | -11.86 | -1.53 | 0.242 | 1.424 | 0.657 | 3.0% | 0.666 |
| Iter 3b: Calibrated SFL (T2) + Native Ctx (Full) | 25.57 | -12.68 | -1.12 | 0.260 | 1.294 | 0.665 | 2.9% | 0.669 |

## 2. Cumulative Progression (`1JN`, `N_support=250`)

| Stage | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Iter 1: Whole-Word (T0) + Pooled Macro | 15.96 | -16.10 | -6.34 | 0.186 | 1.291 | 0.642 | 27.0% | 0.698 |
| Iter 2: Whole-Word (T0) + Contextual Cross-Attn | 16.33 | -13.44 | -5.20 | 0.217 | 1.392 | 0.635 | 27.4% | 0.699 |
| Iter 3a: Calibrated SFL (T2) + T0 Ctx (Zero-Shot) | 18.13 | -13.83 | -3.84 | 0.189 | 1.679 | 0.670 | 10.6% | 0.714 |
| Iter 3b: Calibrated SFL (T2) + Native Ctx (Full) | 17.91 | -16.06 | -3.84 | 0.191 | 1.482 | 0.684 | 9.7% | 0.730 |

## 2. Cumulative Progression (`PHM`, `N_support=1500`)

| Stage | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Iter 1: Whole-Word (T0) + Pooled Macro | 19.58 | -12.28 | -2.78 | 0.402 | 0.981 | 0.625 | 21.4% | 0.689 |
| Iter 2: Whole-Word (T0) + Contextual Cross-Attn | 21.78 | -9.93 | -1.42 | 0.452 | 1.141 | 0.587 | 13.2% | 0.691 |
| Iter 3a: Calibrated SFL (T2) + T0 Ctx (Zero-Shot) | 21.73 | -9.61 | -1.06 | 0.404 | 1.096 | 0.572 | 7.2% | 0.685 |
| Iter 3b: Calibrated SFL (T2) + Native Ctx (Full) | 22.10 | -12.50 | -0.88 | 0.426 | 1.018 | 0.594 | 6.3% | 0.706 |

## 3. Per-Language Breakdown (`1JN`, `N_support=1500`): Iter 2 (`T0+Ctx`) vs Iter 3 (`Calibrated T2+Native Ctx`)

| ISO | Family | Iter 2 chrF++ | Iter 3 chrF++ | ΔchrF++ | Iter 2 Win3 | Iter 3 Win3 | Iter 2 TermCons | Iter 3 TermCons | Iter 2 Blank% | Iter 3 Blank% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ceb` | Austronesian | 35.75 | 36.86 | +1.12 | -0.32 | 0.41 | 0.485 | 0.443 | 4.1% | 3.0% |
| `quc` | Mayan | 20.53 | 20.92 | +0.38 | -6.91 | -5.82 | 0.266 | 0.255 | 3.9% | 2.9% |
| `hun` | Uralic | 18.96 | 19.03 | +0.07 | -1.17 | -0.56 | 0.284 | 0.189 | 3.6% | 2.8% |
| `luo` | Nilotic | 27.91 | 28.29 | +0.39 | 0.23 | 0.47 | 0.389 | 0.358 | 4.3% | 2.9% |
| `arb` | Afro-Asiatic | 21.46 | 21.58 | +0.12 | -0.31 | -1.30 | 0.209 | 0.070 | 7.7% | 2.8% |
| `ena` | Nuclear Trans New Guinea | 25.92 | 26.73 | +0.81 | 0.50 | 0.05 | 0.210 | 0.247 | 4.0% | 3.0% |

## 4. Component Weight Sanity-Check (`1JN`, `N_support=1500`, Leave-One-Out on Iter 3)

| Ablation | chrF++ | ΔchrF++ | FastNat | FastIso Win3 | TermCons | OOV Blank F1 | Blank% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Stack (Calibrated T2 + Native Ctx + Fast) | 25.57 | — | -12.68 | -1.12 | 0.260 | 0.669 | 2.9% |
| - FastIso/FastNat Bridge | 25.68 | +0.11 | -12.38 | -1.20 | 0.252 | 0.669 | 2.9% |
| - Iterative Remasking & Fast Bridge | 25.54 | -0.03 | -13.34 | -1.24 | 0.260 | 0.668 | 2.9% |
| - Same-Concept Bias (w_rel=0) | 25.68 | +0.11 | -12.06 | -1.11 | 0.264 | 0.669 | 2.9% |
| - 4 Book Register Slots | 25.75 | +0.18 | -12.11 | -1.12 | 0.260 | 0.669 | 2.9% |
| - Top-4 Neighbor Verse Slots | 24.74 | -0.83 | -13.03 | -1.63 | 0.271 | 0.567 | 4.5% |
| - All Macro Cross-Attn (2A Micro-Only) | 16.17 | -9.40 | -68.07 | -9.37 | 0.123 | 0.590 | 4.2% |

## 4. Component Weight Sanity-Check (`1JN`, `N_support=250`, Leave-One-Out on Iter 3)

| Ablation | chrF++ | ΔchrF++ | FastNat | FastIso Win3 | TermCons | OOV Blank F1 | Blank% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full Stack (Calibrated T2 + Native Ctx + Fast) | 17.91 | — | -16.06 | -3.84 | 0.191 | 0.730 | 9.7% |
| - FastIso/FastNat Bridge | 17.98 | +0.08 | -17.26 | -3.93 | 0.178 | 0.730 | 9.7% |
| - Iterative Remasking & Fast Bridge | 17.39 | -0.51 | -19.35 | -4.36 | 0.188 | 0.730 | 9.8% |
| - Same-Concept Bias (w_rel=0) | 17.97 | +0.06 | -16.16 | -3.85 | 0.211 | 0.730 | 9.7% |
| - 4 Book Register Slots | 18.15 | +0.25 | -15.80 | -3.67 | 0.191 | 0.731 | 9.7% |
| - Top-4 Neighbor Verse Slots | 16.45 | -1.45 | -18.09 | -5.14 | 0.176 | 0.647 | 14.6% |
| - All Macro Cross-Attn (2A Micro-Only) | 10.71 | -7.20 | -74.78 | -14.65 | 0.070 | 0.670 | 13.3% |

## 5. Learned Time-Routing Bias `B(t)` Schedule (Iter 3 Native SFL Model)

| Step `t` | `w_disc` | `w_rel` | `w_conf` | `w_reg` |
|---:|---:|---:|---:|---:|
| 1.0 | +0.393 | +0.419 | +0.441 | +0.422 |
| 0.7 | +0.406 | +0.408 | +0.413 | +0.410 |
| 0.4 | +0.421 | +0.390 | +0.382 | +0.397 |
| 0.1 | +0.435 | +0.365 | +0.346 | +0.385 |

## 6. Qualitative `1JN 1:5` Samples (`Iter 2 T0+Ctx` vs `Iter 3 Calibrated T2+Native Ctx`)

### `ceb` (Austronesian) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Mao kini ang mensahe nga among nadungog gikan kaniya ug isangyaw diha kaninyo: Ang Dios kahayag ug diha kaniya wala na gayoy kangitngit.
- **Iter 2 (`T0+Ctx`):** ug ang nakadungog sa Dios pulong kita sa Dios gikan sa sa sa [___:announce] sa pulong sa kangitngit sa kahayag gikan sa Dios sa mga walay sa kangitngit sa kahayag
- **Iter 3 (`Calibrated T2+Native Ctx`):** ug ang pulong sa dios nga kita sa nakadungog gikan sa dios sa ug [___:announ] sa sa kaninyo dios kangitngit sa kahayag sa sa kaniya sa dios wala kangitngit sa kahayag

### `quc` (Mayan) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Are waꞌ ri tzij ri xubꞌij ri Cristo chaqe, rumal riꞌ kaqatzijoj chiꞌwe: Ri Dios are tunal, maj qꞌequꞌmal rukꞌ Areꞌ.
- **Iter 2 (`T0+Ctx`):** ri uj ri ri pa ri ri ri Dios ri Dios pa ri [___:announce] ri Dios pa ri tunal pa ri Dios ri ri ri pa ri qꞌequꞌmal ri Dios
- **Iter 3 (`Calibrated T2+Native Ctx`):** ri we ri ri ri tzij tunal ri ri ri ri pa ri [___:announ] ri tunal ri ri pa ri tunal ri dios ri che ri man ri qꞌequꞌmal ri dios

### `hun` (Uralic) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Ez pedig az üzenet, amelyet tőle hallottunk és hirdetünk nektek, hogy Isten világosság és nincs benne semmi sötétség.
- **Iter 2 (`T0+Ctx`):** és ezt a világosság a hallottam a őt [___:announce] és az Isten őt és a világosság a és a világosság
- **Iter 3 (`Calibrated T2+Native Ctx`):** és a világosságot a sötétségnk az haól őt és [___:announ] és az isten a sötétség és a sötétség és nem sötétség a világosság

### `arb` (Afro-Asiatic) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** وَهَذَا هُوَ الْخَبَرُ الَّذِي سَمِعْنَاهُ مِنَ الْمَسِيحِ وَنُعْلِنُهُ لَكُمْ: إِنَّ اللهَ نُورٌ، وَلَيْسَ فِيهِ ظَلامٌ الْبَتَّةَ.
- **Iter 2 (`T0+Ctx`):** مِنْ هَذَا هُوَ الَّذِي فِي هَذَا مِنْ هَذَا [___:announce] أَنْ اللهِ هُوَ اللهِ فِي هَذَا هُوَ الَّذِي فِي جَمِيعاً
- **Iter 3 (`Calibrated T2+Native Ctx`):** وَهَذَا الظَّلامُ نَنُّوَا وَسَمِعْتُهُ وَ-[___:announ] وَوَُمْ اللهِ هُوَمُ وَالنُّورَ فِيهُ وَالَّذِي وَمِنْهُ
