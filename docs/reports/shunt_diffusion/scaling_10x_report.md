# 10x Scaling Curve Report: Hierarchical Shunting Masked-Diffusion

- **Model:** `HierarchicalShuntDiffuser` (2,004,772 params, `F_DYN=8` with verse coverage, zero language-ID embeddings, device `mps`)
- **10x Dataset:** 1650 unique zero-leakage train episodes + 35 val episodes (156-language pool across 11 disjoint families)
- **Training Runtime:** 1926.1s (15,900 steps) | **Eval Runtime:** 332.1s

## 1. Training & Validation Trajectory (`1x → 10x`)

| Step | Scale | Train Loss | Val Loss | Val CandAcc | Val RemaskAcc | Val Blank F1 | ms/step |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1590 | 1.0x | 3.8246 | 3.6017 | 0.234 | 0.877 | 0.707 | 123.3 |
| 3180 | 2.0x | 3.5396 | 3.5084 | 0.236 | 0.893 | 0.735 | 114.4 |
| 4770 | 3.0x | 3.4769 | 3.4805 | 0.242 | 0.936 | 0.741 | 117.2 |
| 6360 | 4.0x | 3.4393 | 3.4533 | 0.240 | 0.915 | 0.738 | 116.6 |
| 7950 | 5.0x | 3.4284 | 3.5072 | 0.240 | 0.925 | 0.744 | 115.6 |
| 9540 | 6.0x | 3.3985 | 3.4751 | 0.242 | 0.925 | 0.747 | 116.2 |
| 11130 | 7.0x | 3.3760 | 3.4769 | 0.244 | 0.924 | 0.748 | 125.2 |
| 12720 | 8.0x | 3.3428 | 3.4048 | 0.245 | 0.923 | 0.748 | 126.2 |
| 14310 | 9.0x | 3.3221 | 3.4525 | 0.245 | 0.924 | 0.748 | 128.9 |
| 15900 | 10.0x | 3.3201 | 3.4077 | 0.244 | 0.925 | 0.747 | 127.7 |

## 2. Zero-Shot 6-Family Scaling — `1JN` (`N_support=1500`)

| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1B: Non-neural shunting | 21.19 | -27.55 | -2.93 | 0.315 | 0.819 | 0.715 | 3.7% | 0.445 |
| Stage 2B+Fast @ 1x (1,590 steps) | 22.94 | -15.98 | -2.28 | 0.270 | 1.524 | 0.654 | 13.0% | 0.607 |
| Stage 2B+Fast @ 2x (3,180 steps) | 23.75 | -21.65 | -2.78 | 0.265 | 1.346 | 0.687 | 4.4% | 0.604 |
| Stage 2B+Fast @ 5x (7,950 steps) | 26.38 | -13.97 | 0.04 | 0.402 | 0.943 | 0.620 | 4.5% | 0.604 |
| Stage 2B+Fast @ 10x (15,900 steps) | 25.08 | -23.30 | -1.67 | 0.349 | 0.698 | 0.638 | 4.2% | 0.599 |
| Stage 2A: Neural micro-only @ 10x | 19.45 | -54.67 | -5.67 | 0.187 | 0.941 | 0.746 | 5.7% | 0.601 |

## 2. Zero-Shot 6-Family Scaling — `1JN` (`N_support=250`)

| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1B: Non-neural shunting | 15.92 | -31.80 | -6.90 | 0.256 | 0.676 | 0.736 | 13.3% | 0.569 |
| Stage 2B+Fast @ 1x (1,590 steps) | 14.85 | -13.99 | -7.50 | 0.152 | 1.157 | 0.596 | 38.3% | 0.684 |
| Stage 2B+Fast @ 2x (3,180 steps) | 17.88 | -17.26 | -4.34 | 0.246 | 1.232 | 0.678 | 18.0% | 0.691 |
| Stage 2B+Fast @ 5x (7,950 steps) | 18.35 | -11.91 | -2.53 | 0.339 | 0.811 | 0.603 | 26.4% | 0.703 |
| Stage 2B+Fast @ 10x (15,900 steps) | 17.27 | -23.66 | -4.54 | 0.298 | 0.576 | 0.630 | 26.3% | 0.701 |
| Stage 2A: Neural micro-only @ 10x | 12.31 | -69.12 | -13.23 | 0.109 | 0.914 | 0.764 | 18.0% | 0.680 |

## 2. Zero-Shot 6-Family Scaling — `PHM` (`N_support=1500`)

| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1B: Non-neural shunting | 17.55 | -30.54 | -4.63 | 0.412 | 0.585 | 0.702 | 7.7% | 0.566 |
| Stage 2B+Fast @ 1x (1,590 steps) | 17.79 | -8.84 | -3.03 | 0.405 | 1.090 | 0.615 | 32.5% | 0.632 |
| Stage 2B+Fast @ 2x (3,180 steps) | 21.22 | -16.76 | -2.38 | 0.434 | 1.155 | 0.624 | 9.7% | 0.692 |
| Stage 2B+Fast @ 5x (7,950 steps) | 23.47 | -13.58 | -0.00 | 0.529 | 0.901 | 0.531 | 10.9% | 0.678 |
| Stage 2B+Fast @ 10x (15,900 steps) | 21.77 | -22.49 | -2.59 | 0.443 | 0.724 | 0.556 | 12.3% | 0.684 |
| Stage 2A: Neural micro-only @ 10x | 17.39 | -40.06 | -5.21 | 0.291 | 0.836 | 0.675 | 13.2% | 0.681 |

## 3. Per-Language `1x → 10x` Delta (`1JN`, `N_support=1500`)

| ISO | Family | 1x chrF++ | 10x chrF++ | 1x FastNat | 10x FastNat | 1x Win3 | 10x Win3 | 10x TermCons | 10x Blank% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ceb` | Austronesian | 34.11 | 40.37 | -13.17 | -5.05 | -1.52 | 1.31 | 0.680 | 4.2% |
| `quc` | Mayan | 21.24 | 19.27 | -30.38 | -61.05 | -7.08 | -8.55 | 0.181 | 3.9% |
| `hun` | Uralic | 18.46 | 21.26 | -6.18 | -4.41 | -1.03 | 0.40 | 0.347 | 3.9% |
| `luo` | Nilotic | 27.43 | 30.39 | -8.06 | -4.99 | 0.10 | 1.61 | 0.579 | 4.2% |
| `arb` | Afro-Asiatic | 12.02 | 22.21 | -2.59 | -6.48 | -4.00 | 0.10 | 0.244 | 5.4% |
| `ena` | Nuclear Trans New Guinea | 24.35 | 16.99 | -35.51 | -57.84 | -0.15 | -4.90 | 0.062 | 4.0% |

## 4. Qualitative `1JN 1:5` Progression (`1x → 10x` vs `10x Micro-only`)

### `ceb` (Austronesian) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Mao kini ang mensahe nga among nadungog gikan kaniya ug isangyaw diha kaninyo: Ang Dios kahayag ug diha kaniya wala na gayoy kangitngit.
- **10x Micro-only (`2A`):** ug niini ang sa sa sa sa sa sa sa kaniya kaniya ug [___:announce] sa sa Dios sa kahayag kahayag ug sa kaniya sa ang sa sa kangitngit sa tanan
- **1x Shunt (`2B+Fast`):** ug ang nakadungog sa mga pulong sa mga sa sa sa sa sa [___:announce] sa pulong sa kangitngit sa kahayag gikan sa Dios sa Dios ug walay kangitngit sa kahayag
- **10x Shunt (`2B+Fast`):** ug ang kangitngit sa sa pulong sa sa nadungog gikan kaniya kaniya ug [___:announce] sa sa Dios ang kahayag kahayag ug sa kaniya ug ang walay walay kangitngit sa tanan

### `quc` (Mayan) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Are waꞌ ri tzij ri xubꞌij ri Cristo chaqe, rumal riꞌ kaqatzijoj chiꞌwe: Ri Dios are tunal, maj qꞌequꞌmal rukꞌ Areꞌ.
- **10x Micro-only (`2A`):** xuquje we ri ri ri ri ri ri ri ri ri ri ri [___:announce] ri ri ri ri ri ri ri ri ri ri ri ri ri ri ri Dios
- **1x Shunt (`2B+Fast`):** ri Dios ri Dios ri Dios ri tunal ri tunal ri ri ri [___:announce] ri Dios ri ri kꞌo pa ri ri Dios pa ri qꞌequꞌmal ri qꞌequꞌmal ri Dios
- **10x Shunt (`2B+Fast`):** xuquje ri ri ri ri tunal ri ri ri ri ri tunal ri [___:announce] ri ri Dios ri tunal tunal ri pa ri ri ri man man qꞌequꞌmal ri Dios

### `arb` (Afro-Asiatic) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** وَهَذَا هُوَ الْخَبَرُ الَّذِي سَمِعْنَاهُ مِنَ الْمَسِيحِ وَنُعْلِنُهُ لَكُمْ: إِنَّ اللهَ نُورٌ، وَلَيْسَ فِيهِ ظَلامٌ الْبَتَّةَ.
- **10x Micro-only (`2A`):** هَذَا هَذَا النُّورَ النُّورَ النُّورَ سَمِعَ مِنْ فِي [___:announce] فِي اللهِ هُوَ فِي فِي فِي هُوَ فِي فِي جَمِيعاً
- **1x Shunt (`2B+Fast`):** مِنْ هَذَا [___:the] [___:message] [___:have] [___:heard] [___:from] [___:and] [___:announce] [___:to] [___:god] [___:is] [___:and] [___:in] [___:him] [___:is] [___:no] [___:at] [___:all]
- **10x Shunt (`2B+Fast`):** عَلَى هَذَا هُوَ النُّورَ قَدْ سَمِعَ مِنْ فِي [___:announce] أَنْ اللهِ هُوَ هُوَ فِي لَهُ هُوَ لَا فِي جَمِيعاً
