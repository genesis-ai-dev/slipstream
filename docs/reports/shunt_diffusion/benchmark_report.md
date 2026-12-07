# Hierarchical Shunting Masked-Diffusion Benchmark Report

- **Model:** `HierarchicalShuntDiffuser` (2,031,074 params, zero language-ID embeddings, device `mps`)
- **Best Validation Loss:** 3.4144
- **Evaluation Runtime:** 235.9s across 6 held-out Glottolog language families
- **Held-out Test Families (zero-shot):** Austronesian (`ceb`), Mayan (`quc`), Uralic (`hun`), Nilotic (`luo`), Afro-Asiatic (`arb`), Nuclear Trans New Guinea (`ena`)
- **Held-out Books:** `PHM` (25 verses), `1JN` (105 verses)

## Aggregate Across 6 Unseen Families — `PHM` (`N_support=1500`)

| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 | Max4gJac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1A: Non-neural verse-only | 17.41 | -24.09 | -6.18 | 0.352 | 1.372 | 0.694 | 8.2% | 0.567 | 0.324 |
| Stage 1B: Non-neural shunting | 17.54 | -30.54 | -4.65 | 0.412 | 0.585 | 0.702 | 7.7% | 0.566 | 0.308 |
| Stage 2A: Neural micro-only | 13.90 | -50.49 | -9.80 | 0.224 | 0.856 | 0.745 | 19.6% | 0.638 | 0.297 |
| Stage 2B: Neural shunting | 18.63 | -11.76 | -3.11 | 0.354 | 1.052 | 0.626 | 24.2% | 0.654 | 0.443 |
| Stage 2B+Fast: Neural shunt + FastIso/FastNat | 18.67 | -13.07 | -3.17 | 0.376 | 0.935 | 0.631 | 24.1% | 0.654 | 0.451 |

## Aggregate Across 6 Unseen Families — `PHM` (`N_support=250`)

| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 | Max4gJac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1A: Non-neural verse-only | 14.61 | -21.80 | -8.05 | 0.378 | 1.349 | 0.669 | 21.1% | 0.683 | 0.213 |
| Stage 1B: Non-neural shunting | 14.51 | -26.54 | -7.18 | 0.376 | 0.558 | 0.690 | 21.0% | 0.682 | 0.211 |
| Stage 2A: Neural micro-only | 8.28 | -41.28 | -12.91 | 0.178 | 0.397 | 0.738 | 50.6% | 0.718 | 0.195 |
| Stage 2B: Neural shunting | 9.66 | -11.68 | -7.42 | 0.202 | 0.631 | 0.635 | 58.2% | 0.722 | 0.191 |
| Stage 2B+Fast: Neural shunt + FastIso/FastNat | 9.99 | -10.01 | -6.90 | 0.270 | 0.607 | 0.631 | 58.2% | 0.720 | 0.209 |

## Aggregate Across 6 Unseen Families — `1JN` (`N_support=1500`)

| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 | Max4gJac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1A: Non-neural verse-only | 20.00 | -30.10 | -5.43 | 0.219 | 1.562 | 0.738 | 4.0% | 0.438 | 0.331 |
| Stage 1B: Non-neural shunting | 21.12 | -27.45 | -2.95 | 0.315 | 0.815 | 0.716 | 3.7% | 0.445 | 0.283 |
| Stage 2A: Neural micro-only | 15.70 | -71.86 | -10.42 | 0.151 | 0.940 | 0.790 | 8.3% | 0.586 | 0.292 |
| Stage 2B: Neural shunting | 23.76 | -16.87 | -2.41 | 0.237 | 1.487 | 0.668 | 6.0% | 0.599 | 0.316 |
| Stage 2B+Fast: Neural shunt + FastIso/FastNat | 23.81 | -16.33 | -2.39 | 0.234 | 1.459 | 0.668 | 5.9% | 0.598 | 0.305 |

## Aggregate Across 6 Unseen Families — `1JN` (`N_support=250`)

| Variant | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | FillPrec | Blank% | OOV Blank F1 | Max4gJac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1A: Non-neural verse-only | 15.03 | -32.99 | -9.42 | 0.169 | 1.591 | 0.751 | 12.5% | 0.568 | 0.264 |
| Stage 1B: Non-neural shunting | 15.88 | -31.87 | -6.97 | 0.260 | 0.679 | 0.736 | 13.3% | 0.568 | 0.241 |
| Stage 2A: Neural micro-only | 9.74 | -68.36 | -15.07 | 0.063 | 0.837 | 0.788 | 30.2% | 0.652 | 0.208 |
| Stage 2B: Neural shunting | 14.96 | -17.67 | -6.59 | 0.156 | 1.305 | 0.646 | 31.8% | 0.674 | 0.224 |
| Stage 2B+Fast: Neural shunt + FastIso/FastNat | 15.08 | -16.39 | -6.29 | 0.163 | 1.337 | 0.649 | 31.5% | 0.675 | 0.223 |

## Per-Language Breakdown — `1JN` (`N_support=1500`): Stage 2A Micro vs Stage 2B+Fast Shunt

| ISO | Family | 2A chrF++ | 2B+F chrF++ | 2A Win3 | 2B+F Win3 | 2A TermCons | 2B+F TermCons | 2A LexEnt↓ | 2B+F LexEnt↓ | 2B+F Blank% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ceb` | Austronesian | 26.61 | 32.87 | -7.41 | -2.24 | 0.237 | 0.330 | 0.768 | 1.206 | 4.6% |
| `quc` | Mayan | 9.13 | 19.72 | -23.11 | -9.07 | 0.064 | 0.202 | 0.251 | 1.426 | 4.3% |
| `hun` | Uralic | 12.22 | 18.09 | -7.79 | -2.06 | 0.158 | 0.232 | 1.312 | 1.230 | 4.4% |
| `luo` | Nilotic | 19.37 | 26.93 | -6.08 | -0.22 | 0.253 | 0.305 | 1.404 | 1.275 | 5.2% |
| `arb` | Afro-Asiatic | 13.99 | 20.19 | -6.44 | -0.54 | 0.058 | 0.163 | 1.383 | 1.317 | 12.4% |
| `ena` | Nuclear Trans New Guinea | 12.90 | 25.05 | -11.68 | -0.20 | 0.136 | 0.173 | 0.521 | 2.298 | 4.2% |

## Shunting Round Trace (`ceb` `1JN`, `N_support=1500`, Stage 2B+Fast)

| Round | Unmasked | Remasked | Blanks | Mean Token Entropy | Book Lex Entropy↓ | FastIso Splits | FastNat Flags |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 74/2791 | 21 | 0 | 2.961 | 0.000 | 0 | 0 |
| 2 | 292/2791 | 82 | 0 | 2.919 | 0.075 | 8 | 35 |
| 3 | 637/2791 | 180 | 0 | 2.820 | 0.390 | 8 | 93 |
| 4 | 1088/2791 | 307 | 1 | 2.650 | 0.652 | 8 | 138 |
| 5 | 1614/2791 | 455 | 2 | 2.444 | 0.971 | 8 | 190 |
| 6 | 2791/2791 | 0 | 129 | 2.237 | 1.206 | 0 | 0 |

## Qualitative 1 John Verse & Fill-in-the-Blank Examples

### `ceb` (Austronesian, `N_support=1500`) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Mao kini ang mensahe nga among nadungog gikan kaniya ug isangyaw diha kaninyo: Ang Dios kahayag ug diha kaniya wala na gayoy kangitngit.
- **Stage 2A (Micro-only):** ug nadungog ang sa sa sa sa sa sa sa kaniya sa sa [___:announce] sa sa Dios sa kahayag kahayag sa sa kaniya sa sa sa sa kangitngit sa kahayag
- **Stage 2B+Fast (Shunt):** ug nadungog gikan sa kangitngit sa kahayag sa ang gikan kaniya gikan sa [___:announce] sa gikan sa kangitngit sa kahayag gikan sa mga sa ang gikan sa kangitngit sa kahayag
- **Sample Round-1 -> Final Revisions:** 1JN 2:12[am]: `ako` -> `sa`; 1JN 3:4[sin]: `sala` -> `sa`; 1JN 4:16[in]: `sa` -> `mituo`

### `ceb` (Austronesian, `N_support=250`) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Mao kini ang mensahe nga among nadungog gikan kaniya ug isangyaw diha kaninyo: Ang Dios kahayag ug diha kaniya wala na gayoy kangitngit.
- **Stage 2A (Micro-only):** ug sa sa sa [___:message] [___:message] sa sa sa sa sa sa [___:announce] sa sa sa sa sa sa sa sa sa sa sa sa sa sa sa Dios
- **Stage 2B+Fast (Shunt):** ug sa gikan sa [___:message] [___:message] kita sa sa gikan sa sa [___:announce] gikan sa mga sa sa kangitngit gikan sa kangitngit sa Dios gikan sa kangitngit sa Dios
- **Sample Round-1 -> Final Revisions:** 1JN 2:16[in]: `sa` -> `mga`; 1JN 4:16[come]: `sa` -> `Dios`; 1JN 5:19[of]: `sa` -> `Dios`; 1JN 5:19[of]: `sa` -> `ug`

### `quc` (Mayan, `N_support=1500`) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Are waꞌ ri tzij ri xubꞌij ri Cristo chaqe, rumal riꞌ kaqatzijoj chiꞌwe: Ri Dios are tunal, maj qꞌequꞌmal rukꞌ Areꞌ.
- **Stage 2A (Micro-only):** ri ri ri ri ri ri ri ri ri ri ri ri ri [___:announce] ri ri ri ri ri ri ri ri ri ri ri ri ri ri ri Dios
- **Stage 2B+Fast (Shunt):** ri winaq ri tunal ri tunal ri Dios pa ri Dios ri ri [___:announce] ri pa ri tunal ri tunal ri ri ri ri ri pa ri qꞌequꞌmal ri Dios
- **Sample Round-1 -> Final Revisions:** 1JN 1:2[father]: `ri` -> `Tataxel`; 1JN 2:16[of]: `ri` -> `ronojel`; 1JN 2:16[flesh]: `ri` -> `kꞌaslemal`; 1JN 2:16[from]: `ri` -> `pa`

### `quc` (Mayan, `N_support=250`) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Are waꞌ ri tzij ri xubꞌij ri Cristo chaqe, rumal riꞌ kaqatzijoj chiꞌwe: Ri Dios are tunal, maj qꞌequꞌmal rukꞌ Areꞌ.
- **Stage 2A (Micro-only):** ri ri ri ri ri [___:message] ri ri ri ri ri ri ri [___:announce] ri ri ri ri ri ri ri ri ri ri ri ri ri ri ri ri
- **Stage 2B+Fast (Shunt):** ri winaq ri winaq ri [___:message] ri ri winaq ri ri winaq ri [___:announce] che ri Dios pa ri tunal ri ri che ri winaq ri ri che ri Dios
- **Sample Round-1 -> Final Revisions:** 1JN 2:16[father]: `ri` -> `utat`; 1JN 4:13[and]: `ri` -> `Uxlabꞌixel`

### `arb` (Afro-Asiatic, `N_support=1500`) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** وَهَذَا هُوَ الْخَبَرُ الَّذِي سَمِعْنَاهُ مِنَ الْمَسِيحِ وَنُعْلِنُهُ لَكُمْ: إِنَّ اللهَ نُورٌ، وَلَيْسَ فِيهِ ظَلامٌ الْبَتَّةَ.
- **Stage 2A (Micro-only):** وَسَمِعْتُ هَذَا النُّورَ فِي النُّورَ فِي مِنْ فِي [___:announce] فِي اللهِ هُوَ فِي فِي فِي هُوَ فِي فِي جَمِيعاً
- **Stage 2B+Fast (Shunt):** مِنْ هَذَا هُوَ هَذَا هُوَ هُوَ مِنْ هَذَا [___:announce] أَنْ اللهِ هُوَ اللهَ فِي هَذَا هُوَ الَّذِي فِي اللهِ
- **Sample Round-1 -> Final Revisions:** 1JN 2:11[but]: `بَلْ` -> `وَكُلُّ`

### `arb` (Afro-Asiatic, `N_support=250`) — 1JN 1:5
- **Source (BSB):** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** وَهَذَا هُوَ الْخَبَرُ الَّذِي سَمِعْنَاهُ مِنَ الْمَسِيحِ وَنُعْلِنُهُ لَكُمْ: إِنَّ اللهَ نُورٌ، وَلَيْسَ فِيهِ ظَلامٌ الْبَتَّةَ.
- **Stage 2A (Micro-only):** عَلَى هَذَا فِي [___:message] [___:have] [___:heard] مِنْ فِي [___:announce] [___:to] اللهِ [___:is] فِي فِي [___:him] [___:is] [___:no] [___:at] [___:all]
- **Stage 2B+Fast (Shunt):** عَلَى [___:this] [___:the] [___:message] [___:have] [___:heard] [___:from] [___:and] [___:announce] [___:to] [___:god] [___:is] [___:and] [___:in] [___:him] [___:is] [___:no] [___:at] [___:all]
