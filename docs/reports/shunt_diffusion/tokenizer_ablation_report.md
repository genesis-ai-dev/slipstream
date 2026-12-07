# SFL Multi-Rank & Skip-Pheme Tokenizer Ablation Report (`1JN`, 6 Unseen Families)

- **Runtime:** 555.1s | **Neural Checkpoint:** `ckpt_5x.pt` (zero-shot, NOT retrained on T1/T2 units)

## 1. Intrinsic Sparsity & Pool Coverage (`N_support=1500`)

| Tokenizer | OOV Rate↓ | Pool Cov (C=48)↑ | Avg Len | Fertility Skew↓ | RoundTrip | #Morph | #Groups | #Circ | #Skel | #Frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T0: Whole-Word | 8.25% | 61.5% | 24.7 | 0.263 | 100.0% | 0 | 0 | 0 | 0 | 0 |
| T1: Morpheme + SFL Group | 3.00% | 65.7% | 39.1 | 0.371 | 100.0% | 100 | 71 | 0 | 0 | 0 |
| T2: T1 + Word/Clause Skip-Phemes | 3.05% | 61.7% | 38.5 | 0.309 | 100.0% | 100 | 69 | 30 | 228 | 40 |

## 1. Intrinsic Sparsity & Pool Coverage (`N_support=250`)

| Tokenizer | OOV Rate↓ | Pool Cov (C=48)↑ | Avg Len | Fertility Skew↓ | RoundTrip | #Morph | #Groups | #Circ | #Skel | #Frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T0: Whole-Word | 18.02% | 53.4% | 24.7 | 0.263 | 100.0% | 0 | 0 | 0 | 0 | 0 |
| T1: Morpheme + SFL Group | 7.75% | 60.6% | 39.4 | 0.358 | 100.0% | 100 | 41 | 0 | 0 | 0 |
| T2: T1 + Word/Clause Skip-Phemes | 7.85% | 57.7% | 38.8 | 0.338 | 100.0% | 100 | 42 | 30 | 39 | 35 |

## 2. Per-Language OOV Rate (`N_support=1500`) — `T0` vs `T1` vs `T2`

| ISO | Family | T0 OOV↓ | T1 OOV↓ | T2 OOV↓ | T0 Cov↑ | T2 Cov↑ | T2 Sample Skip-Phemes & Frames |
|---|---|---:|---:|---:|---:|---:|---|
| `ceb` | Austronesian | 3.6% | 1.0% | 1.0% | 79.4% | 76.2% | `circ=['ka___an', 'gi___an'] tpl=['_a__a_a_a_a', '_a__u__i'] frm=['sa ___ sa', 'nga ___ sa']` |
| `quc` | Mayan | 3.1% | 1.3% | 1.5% | 69.2% | 63.0% | `circ=['chu___xik', 'chu___ik'] tpl=['_a_a_i_i_', '_i__a_i_'] frm=['man ___ ta', 'ri ___ ri']` |
| `hun` | Uralic | 13.2% | 6.8% | 6.9% | 57.1% | 55.8% | `circ=['meg___ák', 'meg___ta'] tpl=['_e__é_e', 'e__e_e_'] frm=['a ___ és', 'és ___ a']` |
| `luo` | Nilotic | 7.4% | 1.8% | 1.8% | 61.0% | 59.7% | `circ=['no___gi', 'no___ogi'] tpl=['__a_', 'o__e_o'] frm=['gi ___ kod', 'kata ___ kata']` |
| `arb` | Afro-Asiatic | 21.3% | 6.6% | 6.7% | 34.5% | 53.7% | `circ=['مُ___ِينَ', 'مُ___ينَ'] tpl=['_َتَ_َا_َ_َ', 'ا_ْوَ_ْ_ِ'] frm=['نَّ ___ قَدْ', 'مَا ___ فِي']` |
| `ena` | Nuclear Trans New Guinea | 0.9% | 0.3% | 0.4% | 67.8% | 62.0% | `circ=['ig___laŋ', 'mɨŋa___ci'] tpl=['_ɨ_a_i', '_ɨ_ɨ_ɨ_ɨ_ɨ_ɨ'] frm=['ma ___ uami', 'aba ___ uami']` |

## 3. End-to-End Surface Translation Quality (`1JN`, `N_support=1500`)

| Decoder | Tokenizer | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | Blank% | OOV Blank F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 1B | T0: Whole-Word | 21.18 | -27.39 | -2.91 | 0.313 | 0.810 | 3.7% | 0.445 |
| Stage 1B | T1: Morpheme + SFL Group | 15.34 | -47.93 | -10.70 | 0.104 | 0.986 | 3.4% | 0.462 |
| Stage 1B | T2: T1 + Word/Clause Skip-Phemes | 14.89 | -55.95 | -11.72 | 0.105 | 1.064 | 3.7% | 0.458 |
| Stage 2B+Fast (5x) | T0: Whole-Word | 26.32 | -14.02 | -0.06 | 0.398 | 0.950 | 4.5% | 0.604 |
| Stage 2B+Fast (5x) | T1: Morpheme + SFL Group | 20.09 | -20.98 | -6.27 | 0.078 | 1.438 | 2.0% | 0.660 |
| Stage 2B+Fast (5x) | T2: T1 + Word/Clause Skip-Phemes | 15.59 | -48.73 | -9.29 | 0.061 | 1.878 | 2.0% | 0.659 |

## 3. End-to-End Surface Translation Quality (`1JN`, `N_support=250`)

| Decoder | Tokenizer | chrF++ | FastNat | FastIso Win3 | TermCons | LexEnt↓ | Blank% | OOV Blank F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 1B | T0: Whole-Word | 15.85 | -32.05 | -6.99 | 0.260 | 0.671 | 13.2% | 0.569 |
| Stage 1B | T1: Morpheme + SFL Group | 11.73 | -33.82 | -9.95 | 0.085 | 0.832 | 14.5% | 0.572 |
| Stage 1B | T2: T1 + Word/Clause Skip-Phemes | 11.66 | -38.79 | -10.28 | 0.106 | 0.857 | 14.9% | 0.572 |
| Stage 2B+Fast (5x) | T0: Whole-Word | 18.40 | -11.77 | -2.47 | 0.350 | 0.824 | 26.3% | 0.702 |
| Stage 2B+Fast (5x) | T1: Morpheme + SFL Group | 14.73 | -20.46 | -5.86 | 0.102 | 1.202 | 8.5% | 0.739 |
| Stage 2B+Fast (5x) | T2: T1 + Word/Clause Skip-Phemes | 13.40 | -39.34 | -9.00 | 0.073 | 1.794 | 8.1% | 0.737 |

## 4. Per-Language End-to-End `Stage 2B+Fast (5x)` (`1JN`, `N_support=1500`): `T0` vs `T1` vs `T2`

| ISO | Family | T0 chrF++ | T1 chrF++ | T2 chrF++ | T0 FastNat | T2 FastNat | T0 Win3 | T2 Win3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ceb` | Austronesian | 39.84 | 30.38 | 22.73 | -4.49 | -40.33 | 1.16 | -8.43 |
| `quc` | Mayan | 23.58 | 16.80 | 11.47 | -23.95 | -79.30 | -2.11 | -16.27 |
| `hun` | Uralic | 21.01 | 18.29 | 10.97 | -7.14 | -29.75 | 0.42 | -9.78 |
| `luo` | Nilotic | 30.46 | 21.08 | 15.81 | -3.87 | -35.18 | 1.58 | -9.18 |
| `arb` | Afro-Asiatic | 23.39 | 15.87 | 14.94 | -3.17 | -15.58 | 0.98 | -5.97 |
| `ena` | Nuclear Trans New Guinea | 19.61 | 18.13 | 17.62 | -41.49 | -92.23 | -2.38 | -6.11 |

## 5. Qualitative `1JN 1:5` Outputs (`Stage 2B+Fast 5x`, `N_support=1500`)

### `ceb` (Austronesian) — 1JN 1:5
- **Source:** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Mao kini ang mensahe nga among nadungog gikan kaniya ug isangyaw diha kaninyo: Ang Dios kahayag ug diha kaniya wala na gayoy kangitngit.
- **T0 (Whole-Word):** ug ang ang ang sa pulong kita sa sa gikan kaniya kaniya ug [___:announce] sa mao Dios ang kahayag sa ug sa kaniya ug ang walay walay kangitngit sa kahayag
- **T1 (Morpheme+Group):** ug ang kahayan pulo pulo kita kakaug ang gikaniya ug [___:announ] hayagag hay kadios ngitng hay hayag sa kangitng ngitng ngitng wala wala ngitngit ang kang
- **T2 (SFL Skip-Pheme):** ug ang mga mga sa ug sa mga ug sa mga ug ug mga mga ug sa mga [___:announ] [___:announ] ug ug ug sa sa sa hay hay ug sa sa sa ug sa mgaag sa ngitng ug ug mga dios

### `quc` (Mayan) — 1JN 1:5
- **Source:** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Are waꞌ ri tzij ri xubꞌij ri Cristo chaqe, rumal riꞌ kaqatzijoj chiꞌwe: Ri Dios are tunal, maj qꞌequꞌmal rukꞌ Areꞌ.
- **T0 (Whole-Word):** ri we are ri ri tzij ri ri are ri ri tunal ri [___:announce] ri tunal ri tunal ri tunal ri pa ri kꞌo ri man ta qꞌequꞌmal ri Dios
- **T1 (Morpheme+Group):** ri dios ri ri ri tzij tun tun ri ri tun tun tunal ri [___:announ] [___:announ] qꞌequꞌm qꞌequꞌm tun dios ri tun ri ri ri ri ri ri ri qꞌequꞌm ri qꞌequꞌmal ri riel
- **T2 (SFL Skip-Pheme):** ri ri ri ri ri che ri dios ri we we ri ri ri ri ri dios [___:announ] dios ri ri ri ri ri tun tun ri ri ri ri ri ri ri man qꞌequꞌmal qꞌequꞌm ronojel

### `hun` (Uralic) — 1JN 1:5
- **Source:** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** Ez pedig az üzenet, amelyet tőle hallottunk és hirdetünk nektek, hogy Isten világosság és nincs benne semmi sötétség.
- **T0 (Whole-Word):** és ezt a világosságot az hallottam a őt [___:announce] az világosság Isten világosságot és a ott az senki sem minden
- **T1 (Morpheme+Group):** és ezt a haeknk sötétség hahaól őt és [___:announ] sötétség sötétség isten visötétségen sötétség sötétség nincs nem sötétség sötétség sötétség mind
- **T2 (SFL Skip-Pheme):** és az a és a a és a a és a a és [___:announ] a és a és a a a és és a a a a az az mind

### `arb` (Afro-Asiatic) — 1JN 1:5
- **Source:** And this is the message we have heard from Him and announce to you: God is light, and in Him there is no darkness at all.
- **Gold:** وَهَذَا هُوَ الْخَبَرُ الَّذِي سَمِعْنَاهُ مِنَ الْمَسِيحِ وَنُعْلِنُهُ لَكُمْ: إِنَّ اللهَ نُورٌ، وَلَيْسَ فِيهِ ظَلامٌ الْبَتَّةَ.
- **T0 (Whole-Word):** وَسَمِعْتُ هَذَا النُّورَ النُّورَ قَدْ سَمِعَ مِنْ مِنْ [___:announce] أَنْ اللهِ هُوَ فِي فِي لَهُ هُوَ أَحَدٌ فِي جَمِيعاً
- **T1 (Morpheme+Group):** وَهَذَا النُّورَ الالمِنَ المِنَ النُّو الوَ-[___:announ] نُّو مِنَ المِنَ الظَّلا النُّو وَفِي الظَّلا الاحِدٌ مِنَ ظَّلا نُّو مِنَ اللهِ
- **T2 (SFL Skip-Pheme):** وَهَذَا هُوَ الَّذ َّذ هُوَ هُوَ فِي فِي فِي فِي فِي اللهِ [___:announ] هُوَ هُوَ َّذ َّذ لهِ َّذ َّذ فِي فِي اللهِ فِي َّذ لهِ فِي لَى إِلَى اللهِ
