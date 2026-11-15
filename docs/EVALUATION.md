# Evaluation

## Method

- **Protocol (CoNLL 2018 shared task):**
  - Input is the release's raw test text (`*-ud-test.txt`). Every system does its own sentence splitting and
    tokenization.
  - Output is scored against the gold CoNLL-U with the official `conll18_ud_eval.py` (vendored unchanged in
    `udmono/`). The scorer aligns on characters, so tokenization errors carry into every metric.
- **Data:** UD 2.18. Stanza 1.15 is trained on UD 2.18 too, so both systems have the same train and test data.
- **Baselines:** what a user gets, run by us on the same GPU node type (GH200):
  - **Stanza `tb`:** treebank-matched. Each processor uses the model trained on the test treebank, preferring a
    transformer, then a character LM, then neither. This is the main comparison.
  - **Stanza `default_accurate`** and **`default`:** what `stanza.Pipeline(lang)` gives. These are often models
    trained on several treebanks, or on a different treebank.
  - Treebanks marked † are those where Stanza ships no transformer model.
  - Baselines are not retrained. The claim is about end-to-end, user-runnable pipelines.
- **Statistics:**
  - Per treebank, a paired bootstrap over gold test sentences (`tools/signif.py`, 10,000 resamples, two-sided).
    System items are credited to the gold sentence their first character falls in, so systems with different
    sentence splits are compared on the same draws.
  - 🟢 / 🔴 = ours significantly better / worse (p < 0.05), ⚪ = not significant.
  - Across treebanks, a Wilcoxon signed-rank test per metric.
- **Our models:** one seed per treebank, release recipe (`docs/ARCHITECTURE.md`), checkpoint selected on dev only.
- Reproduce with `tools/compare_stanza.sh` (`docs/REPRODUCE.md`).

## Release stage 1: 40 treebanks vs Stanza 1.15 `tb` (test, raw text)

| TB | Tokens | Sentences | Words | UPOS | UFeats | Lemmas | LAS | MLAS | BLEX |
|---|---|---|---|---|---|---|---|---|---|
| ar_padt | 99.99 🟢+0.16 | 99.34 🟢+19.65 | 99.60 🟢+1.57 | 96.99 🟢+1.66 | 95.41 🟢+1.73 | 96.14 🟢+2.33 | 87.48 🟢+4.22 | 80.47 🟢+3.98 | 82.33 🟢+4.51 |
| bg_btb | 99.97 ⚪+0.02 | 99.55 🟢+2.07 | 99.97 ⚪+0.02 | 99.62 🟢+0.43 | 98.51 🟢+0.68 | 98.97 🟢+1.57 | 94.76 🟢+1.19 | 90.13 🟢+2.40 | 91.36 🟢+3.53 |
| cs_pdtc† | 99.99 🟢+0.02 | 98.55 🟢+3.33 | 99.99 🟢+0.02 | 99.22 🟢+0.82 | 98.86 🟢+3.52 | 99.56 🟢+0.52 | 94.89 🟢+3.48 | 91.59 🟢+8.33 | 93.35 🟢+4.82 |
| de_gsd | 99.89 🟢+0.16 | 94.28 🟢+7.71 | 99.88 🟢+0.16 | 97.38 🟢+0.42 | 92.91 🟢+1.26 | 98.13 🟢+0.83 | 86.76 🟢+0.93 | 72.13 🟢+2.64 | 81.31 🟢+2.28 |
| el_gdt | 99.99 ⚪+0.04 | 94.99 ⚪+0.92 | 99.99 ⚪+0.04 | 98.63 🟢+0.34 | 96.77 ⚪+0.23 | 98.00 🟢+1.43 | 93.90 🟢+1.33 | 85.70 🟢+1.49 | 88.56 🟢+4.21 |
| en_ewt | 99.75 🟢+0.38 | 94.59 🟢+4.12 | 99.68 🟢+0.46 | 97.95 🟢+0.69 | 98.32 🟢+0.70 | 98.03 🟢+1.20 | 93.22 🟢+1.03 | 88.79 🟢+1.46 | 89.14 🟢+2.16 |
| en_gum | 99.88 ⚪+0.05 | 97.17 🟢+1.13 | 99.85 ⚪+0.04 | 98.52 ⚪+0.02 | 98.36 ⚪+0.01 | 99.02 🟢+0.27 | 93.39 ⚪-0.22 | 88.86 ⚪-0.09 | 90.24 ⚪+0.21 |
| es_ancora | 99.99 ⚪-0.00 | 99.36 ⚪+0.15 | 99.98 ⚪+0.00 | 99.20 🟢+0.08 | 99.01 🟢+0.36 | 99.63 🟢+0.30 | 93.77 🟢+0.88 | 89.36 🟢+1.81 | 90.97 🟢+1.80 |
| et_edt† | 99.96 ⚪+0.02 | 96.54 🟢+3.92 | 99.96 ⚪+0.02 | 98.43 🟢+1.53 | 97.89 🟢+2.55 | 97.43 🟢+1.83 | 91.07 🟢+6.15 | 87.40 🟢+9.67 | 87.43 🟢+8.48 |
| eu_bdt† | 99.99 ⚪+0.01 | 99.92 ⚪-0.08 | 99.99 ⚪+0.01 | 97.15 🟢+1.15 | 94.29 🟢+1.52 | 97.66 🟢+1.48 | 88.44 🟢+5.72 | 78.91 🟢+6.80 | 84.40 🟢+7.53 |
| fa_seraji | 100.00 ⚪+0.01 | 99.25 ⚪+0.00 | 99.91 🟢+0.08 | 98.41 ⚪+0.14 | 98.34 ⚪+0.06 | 98.88 🟢+0.32 | 90.82 🟢+0.55 | 86.42 ⚪+0.05 | 87.30 🟢+0.76 |
| fi_tdt | 99.85 🟢+0.10 | 98.39 🟢+5.92 | 99.84 🟢+0.12 | 98.50 🟢+0.31 | 97.46 🟢+0.37 | 97.09 🟢+0.93 | 93.96 🟢+1.57 | 89.47 🟢+1.31 | 89.80 🟢+2.24 |
| fr_gsd | 99.91 ⚪+0.05 | 97.24 🟢+2.58 | 99.87 🟢+0.15 | 98.56 🟢+0.30 | 98.57 🟢+0.33 | 98.95 🟢+0.42 | 94.73 🟢+1.22 | 90.17 🟢+2.08 | 91.13 🟢+2.08 |
| ga_idt† | 99.88 ⚪-0.01 | 97.24 ⚪+0.00 | 99.88 ⚪-0.01 | 97.03 🟢+0.71 | 91.82 🟢+2.08 | 96.67 🟢+1.32 | 83.74 🟢+2.30 | 67.73 🟢+3.96 | 76.28 🟢+4.34 |
| grc_proiel | 100.00 ⚪+0.00 | 73.07 🟢+19.38 | 100.00 ⚪+0.00 | 98.37 🟢+0.61 | 93.49 🟢+1.33 | 98.11 🟢+0.86 | 86.17 🟢+4.83 | 73.21 🟢+7.33 | 79.82 🟢+7.18 |
| he_htb | 100.00 ⚪+0.05 | 100.00 ⚪+0.31 | 98.81 🟢+4.31 | 96.82 🟢+4.34 | 95.39 🟢+4.09 | 96.78 🟢+5.00 | 90.73 🟢+8.58 | 80.84 🟢+9.59 | 84.59 🟢+10.15 |
| hi_hdtb | 100.00 ⚪+0.00 | 99.82 🟢+0.48 | 100.00 ⚪+0.00 | 98.27 ⚪-0.07 | 94.86 ⚪-0.04 | 99.10 🟢+0.11 | 93.53 ⚪-0.00 | 81.80 ⚪-0.34 | 89.69 ⚪+0.22 |
| hr_set | 99.98 🟢+0.04 | 99.47 🟢+1.50 | 99.98 🟢+0.04 | 98.91 ⚪+0.09 | 97.34 ⚪+0.07 | 98.26 🟢+1.40 | 91.87 ⚪+0.26 | 85.40 ⚪+0.22 | 88.04 🟢+2.17 |
| hu_szeged† | 99.85 ⚪-0.02 | 99.67 ⚪+0.89 | 99.85 ⚪-0.02 | 97.78 🟢+1.58 | 95.55 🟢+2.07 | 97.03 🟢+2.97 | 88.99 🟢+11.42 | 79.73 🟢+13.54 | 84.21 🟢+15.03 |
| hy_armtdp | 99.87 🟢+0.20 | 99.50 ⚪-0.50 | 99.79 🟢+0.24 | 98.44 🟢+0.53 | 94.96 ⚪+0.16 | 98.20 🟢+1.50 | 89.94 🟢+2.73 | 81.28 🟢+3.00 | 86.14 🟢+4.73 |
| id_gsd | 99.84 ⚪+0.01 | 95.63 ⚪+2.04 | 99.73 🟢+0.11 | 94.53 ⚪-0.23 | 96.00 ⚪+0.07 | 98.43 🟢+0.21 | 82.36 ⚪+0.06 | 72.91 ⚪-0.77 | 77.92 ⚪+0.12 |
| it_isdt | 99.98 🟢+0.16 | 99.07 ⚪+0.00 | 99.96 🟢+0.21 | 98.88 🟢+0.37 | 98.59 🟢+0.41 | 99.06 🟢+0.85 | 95.12 🟢+0.78 | 90.10 🟢+1.18 | 91.25 🟢+2.02 |
| ja_gsd | 98.98 🟢+1.01 | 100.00 ⚪+0.92 | 98.98 🟢+1.01 | 98.10 🟢+1.06 | 98.97 🟢+1.01 | 97.85 🟢+1.15 | 92.71 🟢+2.67 | 88.12 🟢+3.30 | 87.90 🟢+3.63 |
| ko_kaist† | 99.96 ⚪-0.04 | 100.00 ⚪+0.07 | 99.96 ⚪-0.04 | 96.83 🟢+1.59 | 99.96 ⚪-0.04 | 95.16 🟢+1.00 | 89.44 🟢+4.07 | 86.00 🟢+5.68 | 83.93 🟢+5.15 |
| la_ittb† | 100.00 ⚪+0.01 | 95.33 🟢+14.67 | 99.99 ⚪+0.01 | 99.35 🟢+0.56 | 98.36 🟢+1.85 | 99.49 🟢+0.41 | 91.92 🟢+5.93 | 87.77 🟢+7.93 | 90.24 🟢+5.92 |
| mt_mudt | 99.82 ⚪+0.02 | 86.49 🟢+5.13 | 99.82 ⚪+0.02 | 96.25 🔴-1.25 | 99.82 ⚪+0.02 | 99.82 ⚪+0.02 | 83.79 ⚪-0.73 | 73.80 🔴-2.78 | 77.51 🔴-1.70 |
| nl_alpino | 99.90 🟢+0.16 | 93.23 🟢+2.69 | 99.90 🟢+0.16 | 98.18 🟢+0.91 | 98.17 🟢+0.78 | 96.82 🟢+1.47 | 93.93 🟢+1.26 | 88.18 🟢+2.26 | 87.23 🟢+3.70 |
| pl_pdb | 99.94 ⚪+0.04 | 99.66 🟢+1.11 | 99.93 🟢+0.04 | 99.36 🟢+0.38 | 97.52 🟢+1.15 | 98.72 🟢+1.13 | 95.58 🟢+0.63 | 91.17 🟢+2.50 | 93.05 🟢+2.34 |
| pt_bosque | 99.85 ⚪-0.02 | 98.15 🟢+6.40 | 99.81 ⚪+0.03 | 98.13 ⚪+0.07 | 97.47 ⚪+0.06 | 98.69 🟢+0.42 | 91.82 🟢+0.97 | 83.87 🟢+0.93 | 87.29 🟢+1.80 |
| ru_syntagrus | 99.73 ⚪-0.01 | 99.21 🟢+0.44 | 99.73 ⚪-0.01 | 98.88 🟢+0.53 | 97.96 🟢+1.37 | 98.79 🟢+0.82 | 94.26 🟢+1.12 | 90.95 🟢+3.15 | 92.77 🟢+2.39 |
| sl_ssj | 99.98 ⚪+0.02 | 99.77 ⚪+0.27 | 99.98 ⚪+0.02 | 99.23 🟢+0.21 | 98.44 🟢+0.72 | 99.26 🟢+1.36 | 95.44 🟢+0.57 | 91.72 🟢+1.53 | 93.08 🟢+2.69 |
| sv_talbanken | 100.00 🟢+0.04 | 99.59 🟢+1.07 | 100.00 🟢+0.04 | 99.26 🟢+0.26 | 98.16 🟢+0.48 | 98.75 🟢+0.68 | 93.94 🟢+0.97 | 89.59 🟢+1.70 | 91.36 🟢+1.94 |
| ta_ttb | 99.77 ⚪+0.14 | 100.00 ⚪+0.00 | 94.47 🟢+3.16 | 83.52 🟢+3.22 | 85.90 🟢+2.81 | 90.47 🟢+5.75 | 63.69 🟢+5.18 | 54.26 🟢+4.41 | 58.19 🟢+6.82 |
| tr_imst | 99.69 🔴-0.21 | 97.78 ⚪+0.59 | 98.67 🟢+0.57 | 94.62 🟢+1.08 | 91.94 ⚪-0.06 | 96.51 🟢+0.94 | 74.17 🟢+1.77 | 63.24 ⚪+0.12 | 69.63 🟢+1.93 |
| ug_udt† | 99.76 ⚪+0.14 | 88.48 🟢+4.24 | 99.76 ⚪+0.14 | 90.87 🟢+1.30 | 87.80 ⚪+0.03 | 98.05 🟢+2.60 | 72.54 🟢+9.02 | 55.95 🟢+7.98 | 68.56 🟢+12.58 |
| ur_udtb | 100.00 ⚪+0.00 | 98.60 ⚪-0.00 | 100.00 ⚪+0.00 | 95.06 🔴-0.53 | 84.11 🔴-0.99 | 97.59 🟢+1.96 | 84.68 ⚪-0.37 | 61.06 🔴-1.09 | 77.74 ⚪-0.01 |
| vi_vtb | 96.61 🟢+5.16 | 99.81 🟢+0.94 | 96.61 🟢+5.16 | 90.43 🟢+4.65 | 96.61 🟢+5.16 | 96.48 🟢+11.72 | 68.10 🟢+7.92 | 58.71 🟢+7.29 | 64.11 🟢+13.06 |
| wo_wtb† | 99.97 ⚪+0.04 | 94.11 ⚪+0.14 | 99.55 ⚪+0.15 | 95.10 🟢+1.06 | 93.88 🟢+1.04 | 95.93 🟢+1.78 | 81.00 🟢+4.01 | 68.53 🟢+4.96 | 72.76 🟢+6.31 |
| zh_gsd† | 97.93 🟢+3.25 | 99.40 ⚪+0.60 | 97.93 🟢+3.25 | 95.17 🟢+4.68 | 97.33 🟢+3.46 | 97.81 🟢+3.21 | 84.96 🟢+13.01 | 80.17 🟢+15.26 | 83.14 🟢+14.29 |
| zh_gsdsimp | 97.94 🟢+2.22 | 99.40 ⚪+0.30 | 97.94 🟢+2.22 | 95.11 🟢+1.98 | 97.41 🟢+2.16 | 97.82 🟢+2.17 | 84.97 🟢+3.10 | 79.81 🟢+3.16 | 83.16 🟢+3.73 |


```
Wilcoxon signed-rank over 40 treebanks: udmono vs stanza-tb
metric       n wins ties loss  mean d      W+         p  sig. wins sig. losses
Tokens      36   30    4    6   +0.34   591.5  5.05e-05         14           1
Sentences   35   33    5    2   +2.88   618.0  7.24e-07         21           0
Words       36   32    4    4   +0.59   639.0  1.59e-06         21           0
UPOS        40   36    0    4   +0.94   761.5  2.38e-06         32           2
XPOS        40   34    0    6   +1.06   754.5  3.77e-06         28           2
UFeats      40   36    0    4   +1.11   782.0  5.93e-07         27           1
AllTags     38   32    2    6   +1.18   663.5  2.22e-05         26           4
Lemmas      40   40    0    0   +1.66   820.0  3.71e-08         39           0
UAS         40   37    0    3   +2.65   797.5  1.97e-07         34           0
LAS         39   36    1    3   +3.00   766.0  1.60e-07         34           0
CLAS        40   37    0    3   +3.47   795.0  2.36e-07         33           1
MLAS        40   35    0    5   +3.70   778.0  7.83e-07         32           2
BLEX        40   38    0    2   +4.43   813.0  6.30e-08         35           1
```

**By whether Stanza has a transformer for the treebank** (mean Δ, ours − Stanza `tb`):

| Stanza model | Treebanks | Sentences | UPOS | Lemmas | LAS | MLAS | BLEX |
|---|---|---|---|---|---|---|---|
| transformer | 30 | +2.91 | +0.75 | +1.64 | +1.83 | +2.13 | +3.09 |
| none (†) | 10 | +2.78 | +1.50 | +1.71 | +6.51 | +8.41 | +8.44 |

Significant losses:
- mt_mudt: UPOS, MLAS and BLEX. Stanza uses MaltBERTa there.
- ur_udtb: tagging. Stanza uses MuRIL-large there.
- tr_imst: Tokens, −0.21.

**Against Stanza `default_accurate` and `default`** (summary lines only; full tables in
`$BASE/runs/signif/r40_*`):

```
default_accurate:
metric       n wins ties loss  mean d      W+         p  sig. wins sig. losses
UPOS        38   34    0    4   +1.48   691.0  3.47e-06         32           2
Lemmas      38   38    0    0   +1.75   741.0  8.06e-08         34           0
LAS         37   34    1    3   +3.92   689.0  3.69e-07         32           0
MLAS        38   34    0    4   +6.22   709.0  9.50e-07         31           2
BLEX        38   36    0    2   +5.19   732.0  1.65e-07         33           1
default:
metric       n wins ties loss  mean d      W+         p  sig. wins sig. losses
UPOS        39   39    0    0   +2.06   780.0  5.47e-08         38           0
Lemmas      39   39    0    0   +2.11   780.0  5.47e-08         36           0
LAS         39   39    0    0   +6.50   780.0  5.47e-08         39           0
MLAS        39   39    0    0   +9.76   780.0  5.47e-08         38           0
BLEX        39   39    0    0   +8.40   780.0  5.47e-08         39           0
```

## Speed

Tokens/s on UD 2.18 test raw text, excluding model loading (GH200; CPU = 8 Grace threads).

| TB | udmono GPU | Stanza default GPU | Stanza accurate GPU | Stanza tb GPU | Stanza tb transformer |
|---|---|---|---|---|---|
| cs_pdtc | 4896 | 3668 | 3607 | 3603 | none |
| ru_syntagrus | 3287 | 1297 | 1083 | 1067 | DeepPavlov/rubert-base-cased |
| es_ancora | 3882 | 2820 | 2463 | 2281 | bertin-project/bertin-roberta-base-spanish |
| la_ittb | 3970 | 2508 | 2487 | 2466 | none |
| fr_gsd | 4197 | 1872 | 1390 | 1410 | camembert/camembert-large |
| et_edt | 4462 | 2028 | 2125 | 2144 | none |
| ko_kaist | 2681 | 2467 | 2424 | 2325 | none |
| pl_pdb | 3879 | 1907 | 1552 | 1538 | allegro/herbert-base-cased |
| hi_hdtb | 4800 | 2624 | 349 | 351 | google/muril-large-cased |
| it_isdt | 4125 | 1308 | 1209 | 1152 | dbmdz/electra-base-italian-xxl-cased-discriminator |
| de_gsd | 4119 | 1930 | 1654 | 1515 | german-nlp-group/electra-base-german-uncased |
| ar_padt | 5249 | 1181 | 361 | 354 | aubmindlab/araelectra-base-discriminator |
| sl_ssj | 3060 | 3221 | 2120 | 1780 | EMBEDDIA/crosloengual-bert |
| en_ewt | 2104 | 2909 | 1200 | 1456 | google/electra-large-discriminator |
| en_gum | 4540 | 3377 | 1532 | 2044 | google/electra-large-discriminator |
| grc_proiel | 3334 | — | — | 1824 | pranaydeeps/Ancient-Greek-BERT |
| nl_alpino | 2480 | 2012 | 1401 | 1349 | DTAI-KULeuven/robbert-2023-dutch-large |
| pt_bosque | 4848 | 1514 | 1190 | 1152 | neuralmind/bert-large-portuguese-cased |
| ja_gsd | 5804 | 3366 | — | 1637 | rinna/japanese-roberta-base |
| fi_tdt | 3500 | 1546 | 1208 | 1274 | TurkuNLP/bert-base-finnish-cased-v1 |
| hr_set | 4588 | 2666 | 2289 | 2378 | classla/bcms-bertic |
| he_htb | 3404 | 1579 | 1321 | 566 | imvladikon/alephbertgimmel-base-512 |
| bg_btb | 2494 | 2758 | 2246 | 2279 | rmihaylov/bert-base-bg |
| fa_seraji | 4909 | 2306 | 1273 | 1990 | HooshvareLab/bert-base-parsbert-uncased |
| ur_udtb | 2810 | 2553 | 1948 | 2085 | google/muril-large-cased |
| zh_gsd | 3260 | 3012 | 3171 | 3090 | none |
| zh_gsdsimp | 3238 | 2732 | 1818 | 1846 | hfl/chinese-electra-180g-large-discriminator |
| id_gsd | 2549 | 1830 | 1441 | 1460 | indolem/indobert-base-uncased |
| ga_idt | 3167 | 2021 | 1981 | 1981 | none |
| hy_armtdp | 3476 | 2029 | 1819 | 1918 | xlm-roberta-base |
| eu_bdt | 3975 | 1966 | 2048 | 2048 | none |
| sv_talbanken | 4296 | 2717 | 2290 | 2215 | KBLab/bert-base-swedish-cased |
| el_gdt | 2727 | 2894 | 2481 | 2084 | nlpaueb/bert-base-greek-uncased-v1 |
| tr_imst | 1655 | 1652 | 1373 | 1392 | dbmdz/bert-base-turkish-128k-cased |
| wo_wtb | 3384 | 2235 | 2235 | 2235 | none |
| mt_mudt | 3538 | 2842 | 2463 | 2463 | MaCoCu/MaltBERTa |
| vi_vtb | 3676 | 3222 | 1581 | 1648 | vinai/phobert-large |
| hu_szeged | 3454 | 1632 | 1493 | 1514 | none |
| ug_udt | 3414 | 2066 | 2152 | 2066 | none |
| ta_ttb | 1008 | 772 | 634 | 612 | google/muril-large-cased |

| TB (CPU) | udmono CPU | Stanza default CPU | Stanza accurate CPU | Stanza tb CPU |
|---|---|---|---|---|
| fr_gsd | 222 | 208 | 17 | 17 |
| en_ewt | 129 | 168 | 48 | 45 |
| fi_tdt | 177 | 159 | 35 | 39 |
