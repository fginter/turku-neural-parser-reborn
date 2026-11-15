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

## Release stages 1–2: 60 treebanks vs Stanza 1.15 `tb` (test, raw text)

- **Stage 1 (40):** the 28 treebanks of the Trankit comparison plus 12 more.
- **Stage 2 (20):** chosen to stress the recipe:
  - dev carved from train: gl_treegal, la_perseus, sme_giella, el_gud, and kk_ktb (31 train sentences);
  - tiny train: lt_hse (153 sentences);
  - scripts without spaces: lzh_kyoto, th_tud, ja_gsdluw;
  - second treebanks of a language: fi_ftb, ko_gsd;
  - historical, spoken and code-switched text: sa_vedic, hbo_ptnk, got_proiel, cop_scriptorium, pcm_nsc,
    it_postwita, qaf_arabizi;
  - plus ka_glc and cy_ccg.
- Full tables: `$BASE/runs/signif/r60_{tb,default_accurate,default}/table.{md,html,tex}`.

### Known limitations

- **Coptic (cop_scriptorium; also cop_bohairic in the full release).**
  - XLM-R's vocabulary has no Coptic script: 97–99% of the characters are `<unk>`, so the encoder sees almost
    nothing.
  - Only the character-level parts work. In training, the tagger and parser losses stay flat; the lemmatizer
    learns.
  - Test LAS is 23.7, against Stanza's 70.6 (Stanza is character-based).
  - No other release treebank comes close: the next worst are egy_pc, wuu_shud and cu_proiel, with 10–14% of
    characters unknown before normalization, an overestimate.
  - Not addressed (owner decision).
- **kk_ktb.**
  - The treebank has 31 training sentences, and our dev set is carved from them. Our test LAS is 48.2.
  - Stanza's `tb` model scores 95.2 LAS and 99.9 Tokens, which cannot come from 31 training sentences. Stanza's
    Kazakh model must have been trained on other data, and the overlap with this test set is unknown.
  - The kk_ktb row is therefore not a like-for-like comparison.

| TB | Tokens | Sentences | Words | UPOS | UFeats | Lemmas | LAS | MLAS | BLEX |
|---|---|---|---|---|---|---|---|---|---|
| ar_padt | 99.99 🟢+0.16 | 99.34 🟢+19.65 | 99.60 🟢+1.57 | 96.99 🟢+1.66 | 95.41 🟢+1.73 | 96.14 🟢+2.33 | 87.48 🟢+4.22 | 80.47 🟢+3.98 | 82.33 🟢+4.51 |
| bg_btb | 99.97 ⚪+0.02 | 99.55 🟢+2.07 | 99.97 ⚪+0.02 | 99.62 🟢+0.43 | 98.51 🟢+0.68 | 98.97 🟢+1.57 | 94.76 🟢+1.19 | 90.13 🟢+2.40 | 91.36 🟢+3.53 |
| cop_scriptorium† | 100.00 ⚪+0.00 | 27.64 🔴-5.61 | 78.64 🔴-13.79 | 37.95 🔴-51.78 | 40.86 🔴-49.32 | 72.85 🔴-17.13 | 23.65 🔴-46.95 | 1.88 🔴-59.33 | 11.84 🔴-51.42 |
| cs_pdtc† | 99.99 🟢+0.02 | 98.55 🟢+3.33 | 99.99 🟢+0.02 | 99.22 🟢+0.82 | 98.86 🟢+3.52 | 99.56 🟢+0.52 | 94.89 🟢+3.48 | 91.59 🟢+8.33 | 93.35 🟢+4.82 |
| cy_ccg† | 99.89 ⚪-0.02 | 97.94 ⚪-0.32 | 99.64 ⚪-0.01 | 96.60 🟢+0.77 | 90.69 ⚪+0.25 | 96.29 🟢+1.44 | 83.86 🟢+3.01 | 67.10 🟢+3.30 | 75.56 🟢+5.60 |
| de_gsd | 99.89 🟢+0.16 | 94.28 🟢+7.71 | 99.88 🟢+0.16 | 97.38 🟢+0.42 | 92.91 🟢+1.26 | 98.13 🟢+0.83 | 86.76 🟢+0.93 | 72.13 🟢+2.64 | 81.31 🟢+2.28 |
| el_gdt | 99.99 ⚪+0.04 | 94.99 ⚪+0.92 | 99.99 ⚪+0.04 | 98.63 🟢+0.34 | 96.77 ⚪+0.23 | 98.00 🟢+1.43 | 93.90 🟢+1.33 | 85.70 🟢+1.49 | 88.56 🟢+4.21 |
| el_gud | 100.00 ⚪+0.03 | 98.57 ⚪+0.20 | 99.98 ⚪+0.01 | 98.78 🟢+0.48 | 95.24 ⚪-0.05 | 96.67 🟢+2.18 | 90.19 🟢+1.84 | 79.05 🟢+2.43 | 82.38 🟢+5.78 |
| en_ewt | 99.75 🟢+0.38 | 94.59 🟢+4.12 | 99.68 🟢+0.46 | 97.95 🟢+0.69 | 98.32 🟢+0.70 | 98.03 🟢+1.20 | 93.22 🟢+1.03 | 88.79 🟢+1.46 | 89.14 🟢+2.16 |
| en_gum | 99.88 ⚪+0.05 | 97.17 🟢+1.13 | 99.85 ⚪+0.04 | 98.52 ⚪+0.02 | 98.36 ⚪+0.01 | 99.02 🟢+0.27 | 93.39 ⚪-0.22 | 88.86 ⚪-0.09 | 90.24 ⚪+0.21 |
| es_ancora | 99.99 ⚪-0.00 | 99.36 ⚪+0.15 | 99.98 ⚪+0.00 | 99.20 🟢+0.08 | 99.01 🟢+0.36 | 99.63 🟢+0.30 | 93.77 🟢+0.88 | 89.36 🟢+1.81 | 90.97 🟢+1.80 |
| et_edt† | 99.96 ⚪+0.02 | 96.54 🟢+3.92 | 99.96 ⚪+0.02 | 98.43 🟢+1.53 | 97.89 🟢+2.55 | 97.43 🟢+1.83 | 91.07 🟢+6.15 | 87.40 🟢+9.67 | 87.43 🟢+8.48 |
| eu_bdt† | 99.99 ⚪+0.01 | 99.92 ⚪-0.08 | 99.99 ⚪+0.01 | 97.15 🟢+1.15 | 94.29 🟢+1.52 | 97.66 🟢+1.48 | 88.44 🟢+5.72 | 78.91 🟢+6.80 | 84.40 🟢+7.53 |
| fa_seraji | 100.00 ⚪+0.01 | 99.25 ⚪+0.00 | 99.91 🟢+0.08 | 98.41 ⚪+0.14 | 98.34 ⚪+0.06 | 98.88 🟢+0.32 | 90.82 🟢+0.55 | 86.42 ⚪+0.05 | 87.30 🟢+0.76 |
| fi_ftb | 100.00 ⚪+0.00 | 97.96 🟢+5.33 | 99.99 ⚪-0.01 | 98.24 🟢+1.04 | 98.43 🟢+0.68 | 98.15 🟢+0.69 | 92.36 🟢+1.06 | 88.62 🟢+1.92 | 89.53 🟢+1.87 |
| fi_tdt | 99.85 🟢+0.10 | 98.39 🟢+5.92 | 99.84 🟢+0.12 | 98.50 🟢+0.31 | 97.46 🟢+0.37 | 97.09 🟢+0.93 | 93.96 🟢+1.57 | 89.47 🟢+1.31 | 89.80 🟢+2.24 |
| fr_gsd | 99.91 ⚪+0.05 | 97.24 🟢+2.58 | 99.87 🟢+0.15 | 98.56 🟢+0.30 | 98.57 🟢+0.33 | 98.95 🟢+0.42 | 94.73 🟢+1.22 | 90.17 🟢+2.08 | 91.13 🟢+2.08 |
| ga_idt† | 99.88 ⚪-0.01 | 97.24 ⚪+0.00 | 99.88 ⚪-0.01 | 97.03 🟢+0.71 | 91.82 🟢+2.08 | 96.67 🟢+1.32 | 83.74 🟢+2.30 | 67.73 🟢+3.96 | 76.28 🟢+4.34 |
| gl_treegal† | 99.64 ⚪-0.03 | 96.90 🟢+9.32 | 99.32 🟢+0.90 | 97.84 🟢+3.62 | 96.79 🟢+2.94 | 98.15 🟢+2.08 | 83.17 🟢+11.41 | 74.11 🟢+15.45 | 77.58 🟢+15.36 |
| got_proiel† | 100.00 ⚪+0.00 | 51.06 🟢+11.43 | 100.00 ⚪+0.00 | 96.64 🟢+0.61 | 91.39 🟢+1.92 | 96.84 🟢+0.66 | 78.47 🟢+6.18 | 65.96 🟢+7.84 | 71.71 🟢+7.30 |
| grc_proiel | 100.00 ⚪+0.00 | 73.07 🟢+19.38 | 100.00 ⚪+0.00 | 98.37 🟢+0.61 | 93.49 🟢+1.33 | 98.11 🟢+0.86 | 86.17 🟢+4.83 | 73.21 🟢+7.33 | 79.82 🟢+7.18 |
| hbo_ptnk† | 100.00 ⚪+0.00 | 94.16 ⚪-0.48 | 99.50 🟢+1.01 | 98.24 🟢+1.62 | 97.60 🟢+1.29 | 98.44 🟢+1.44 | 93.11 🟢+4.73 | 86.15 🟢+6.97 | 87.84 🟢+7.10 |
| he_htb | 100.00 ⚪+0.05 | 100.00 ⚪+0.31 | 98.81 🟢+4.31 | 96.82 🟢+4.34 | 95.39 🟢+4.09 | 96.78 🟢+5.00 | 90.73 🟢+8.58 | 80.84 🟢+9.59 | 84.59 🟢+10.15 |
| hi_hdtb | 100.00 ⚪+0.00 | 99.82 🟢+0.48 | 100.00 ⚪+0.00 | 98.27 ⚪-0.07 | 94.86 ⚪-0.04 | 99.10 🟢+0.11 | 93.53 ⚪-0.00 | 81.80 ⚪-0.34 | 89.69 ⚪+0.22 |
| hr_set | 99.98 🟢+0.04 | 99.47 🟢+1.50 | 99.98 🟢+0.04 | 98.91 ⚪+0.09 | 97.34 ⚪+0.07 | 98.26 🟢+1.40 | 91.87 ⚪+0.26 | 85.40 ⚪+0.22 | 88.04 🟢+2.17 |
| hu_szeged† | 99.85 ⚪-0.02 | 99.67 ⚪+0.89 | 99.85 ⚪-0.02 | 97.78 🟢+1.58 | 95.55 🟢+2.07 | 97.03 🟢+2.97 | 88.99 🟢+11.42 | 79.73 🟢+13.54 | 84.21 🟢+15.03 |
| hy_armtdp | 99.87 🟢+0.20 | 99.50 ⚪-0.50 | 99.79 🟢+0.24 | 98.44 🟢+0.53 | 94.96 ⚪+0.16 | 98.20 🟢+1.50 | 89.94 🟢+2.73 | 81.28 🟢+3.00 | 86.14 🟢+4.73 |
| id_gsd | 99.84 ⚪+0.01 | 95.63 ⚪+2.04 | 99.73 🟢+0.11 | 94.53 ⚪-0.23 | 96.00 ⚪+0.07 | 98.43 🟢+0.21 | 82.36 ⚪+0.06 | 72.91 ⚪-0.77 | 77.92 ⚪+0.12 |
| it_isdt | 99.98 🟢+0.16 | 99.07 ⚪+0.00 | 99.96 🟢+0.21 | 98.88 🟢+0.37 | 98.59 🟢+0.41 | 99.06 🟢+0.85 | 95.12 🟢+0.78 | 90.10 🟢+1.18 | 91.25 🟢+2.02 |
| it_postwita | 99.85 🟢+0.19 | 80.27 🟢+18.64 | 99.73 🟢+0.24 | 97.38 ⚪+0.10 | 97.16 ⚪+0.25 | 97.69 🟢+0.76 | 84.43 🟢+1.72 | 76.80 🟢+2.18 | 78.84 🟢+3.13 |
| ja_gsd | 98.98 🟢+1.01 | 100.00 ⚪+0.92 | 98.98 🟢+1.01 | 98.10 🟢+1.06 | 98.97 🟢+1.01 | 97.85 🟢+1.15 | 92.71 🟢+2.67 | 88.12 🟢+3.30 | 87.90 🟢+3.63 |
| ja_gsdluw | 98.19 🟢+1.80 | 100.00 ⚪+0.83 | 98.19 🟢+1.80 | 97.36 🟢+2.00 | 98.19 🟢+1.80 | 96.72 🟢+1.89 | 92.26 🟢+4.65 | 85.99 🟢+6.90 | 84.76 🟢+6.34 |
| ka_glc | 99.77 ⚪+0.08 | 97.81 ⚪-0.64 | 99.54 🟢+0.40 | 97.26 🟢+0.91 | 92.70 ⚪+0.39 | 94.92 🟢+1.17 | 81.81 🟢+2.21 | 72.26 🟢+1.77 | 76.86 🟢+3.50 |
| kk_ktb† | 97.47 🔴-2.41 | 89.65 🔴-10.06 | 97.01 🔴-2.79 | 80.32 🔴-18.32 | 64.48 🔴-33.35 | 65.60 🔴-33.00 | 48.21 🔴-46.98 | 25.66 🔴-67.15 | 26.73 🔴-66.81 |
| ko_gsd† | 99.91 ⚪+0.05 | 98.84 🟢+3.01 | 99.91 ⚪+0.05 | 97.22 🟢+1.37 | 99.73 ⚪+0.09 | 95.40 🟢+1.93 | 87.91 🟢+5.60 | 85.42 🟢+6.55 | 82.58 🟢+7.59 |
| ko_kaist† | 99.96 ⚪-0.04 | 100.00 ⚪+0.07 | 99.96 ⚪-0.04 | 96.83 🟢+1.59 | 99.96 ⚪-0.04 | 95.16 🟢+1.00 | 89.44 🟢+4.07 | 86.00 🟢+5.68 | 83.93 🟢+5.15 |
| la_ittb† | 100.00 ⚪+0.01 | 95.33 🟢+14.67 | 99.99 ⚪+0.01 | 99.35 🟢+0.56 | 98.36 🟢+1.85 | 99.49 🟢+0.41 | 91.92 🟢+5.93 | 87.77 🟢+7.93 | 90.24 🟢+5.92 |
| la_perseus† | 99.92 ⚪-0.01 | 98.09 🔴-1.11 | 98.78 🔴-0.51 | 92.65 🟢+1.87 | 84.29 🟢+2.72 | 87.14 🟢+4.22 | 76.17 🟢+12.70 | 58.18 🟢+12.94 | 62.62 🟢+15.07 |
| lt_hse† | 99.86 🟢+1.14 | 97.25 🟢+30.58 | 99.86 🟢+1.14 | 92.78 🟢+11.11 | 78.81 🟢+7.94 | 86.83 🟢+10.85 | 63.99 🟢+26.10 | 40.83 🟢+20.19 | 51.29 🟢+24.94 |
| lzh_kyoto† | 98.72 🟢+0.96 | 70.81 🟢+26.29 | 98.72 🟢+0.96 | 91.87 🟢+4.01 | 93.00 🟢+2.45 | 98.42 🟢+0.89 | 75.16 🟢+10.86 | 71.22 🟢+12.07 | 74.04 🟢+10.95 |
| mt_mudt | 99.82 ⚪+0.02 | 86.49 🟢+5.13 | 99.82 ⚪+0.02 | 96.25 🔴-1.25 | 99.82 ⚪+0.02 | 99.82 ⚪+0.02 | 83.79 ⚪-0.73 | 73.80 🔴-2.78 | 77.51 🔴-1.70 |
| nl_alpino | 99.90 🟢+0.16 | 93.23 🟢+2.69 | 99.90 🟢+0.16 | 98.18 🟢+0.91 | 98.17 🟢+0.78 | 96.82 🟢+1.47 | 93.93 🟢+1.26 | 88.18 🟢+2.26 | 87.23 🟢+3.70 |
| pcm_nsc† | 99.99 ⚪+0.00 | 100.00 ⚪+0.00 | 99.99 ⚪+0.00 | 98.46 🟢+0.78 | 99.07 🟢+0.33 | 99.38 🟢+0.29 | 91.97 🟢+3.23 | 86.81 🟢+4.51 | 89.19 🟢+3.89 |
| pl_pdb | 99.94 ⚪+0.04 | 99.66 🟢+1.11 | 99.93 🟢+0.04 | 99.36 🟢+0.38 | 97.52 🟢+1.15 | 98.72 🟢+1.13 | 95.58 🟢+0.63 | 91.17 🟢+2.50 | 93.05 🟢+2.34 |
| pt_bosque | 99.85 ⚪-0.02 | 98.15 🟢+6.40 | 99.81 ⚪+0.03 | 98.13 ⚪+0.07 | 97.47 ⚪+0.06 | 98.69 🟢+0.42 | 91.82 🟢+0.97 | 83.87 🟢+0.93 | 87.29 🟢+1.80 |
| qaf_arabizi† | 97.36 ⚪+0.62 | 20.38 🟢+12.88 | 93.67 ⚪+0.62 | 81.24 🟢+4.36 | 84.47 🟢+2.55 | 53.42 🟢+2.77 | 53.93 🟢+6.80 | 38.62 🟢+5.76 | 27.36 🟢+3.69 |
| ru_syntagrus | 99.73 ⚪-0.01 | 99.21 🟢+0.44 | 99.73 ⚪-0.01 | 98.88 🟢+0.53 | 97.96 🟢+1.37 | 98.79 🟢+0.82 | 94.26 🟢+1.12 | 90.95 🟢+3.15 | 92.77 🟢+2.39 |
| sa_vedic† | 100.00 ⚪+0.00 | 51.60 🟢+17.50 | 100.00 ⚪+0.00 | 93.69 🟢+1.59 | 89.78 🟢+3.57 | 94.91 🟢+1.30 | 65.08 🟢+8.59 | 57.05 🟢+10.01 | 61.50 🟢+9.01 |
| sl_ssj | 99.98 ⚪+0.02 | 99.77 ⚪+0.27 | 99.98 ⚪+0.02 | 99.23 🟢+0.21 | 98.44 🟢+0.72 | 99.26 🟢+1.36 | 95.44 🟢+0.57 | 91.72 🟢+1.53 | 93.08 🟢+2.69 |
| sme_giella† | 99.94 🟢+0.27 | 99.65 ⚪-0.17 | 99.94 🟢+0.27 | 91.96 🟢+1.37 | 89.28 🟢+1.96 | 91.02 🟢+2.48 | 68.46 🟢+4.19 | 56.66 🟢+4.55 | 59.97 🟢+5.80 |
| sv_talbanken | 100.00 🟢+0.04 | 99.59 🟢+1.07 | 100.00 🟢+0.04 | 99.26 🟢+0.26 | 98.16 🟢+0.48 | 98.75 🟢+0.68 | 93.94 🟢+0.97 | 89.59 🟢+1.70 | 91.36 🟢+1.94 |
| ta_ttb | 99.77 ⚪+0.14 | 100.00 ⚪+0.00 | 94.47 🟢+3.16 | 83.52 🟢+3.22 | 85.90 🟢+2.81 | 90.47 🟢+5.75 | 63.69 🟢+5.18 | 54.26 🟢+4.41 | 58.19 🟢+6.82 |
| th_tud | 92.46 🟢+2.12 | 79.72 🟢+55.17 | 92.46 🟢+2.12 | 84.83 🟢+2.44 | 92.46 🟢+2.12 | 92.46 🟢+2.12 | 68.49 🟢+7.00 | 60.69 🟢+6.74 | 65.84 🟢+8.18 |
| tr_imst | 99.69 🔴-0.21 | 97.78 ⚪+0.59 | 98.67 🟢+0.57 | 94.62 🟢+1.08 | 91.94 ⚪-0.06 | 96.51 🟢+0.94 | 74.17 🟢+1.77 | 63.24 ⚪+0.12 | 69.63 🟢+1.93 |
| ug_udt† | 99.76 ⚪+0.14 | 88.48 🟢+4.24 | 99.76 ⚪+0.14 | 90.87 🟢+1.30 | 87.80 ⚪+0.03 | 98.05 🟢+2.60 | 72.54 🟢+9.02 | 55.95 🟢+7.98 | 68.56 🟢+12.58 |
| ur_udtb | 100.00 ⚪+0.00 | 98.60 ⚪-0.00 | 100.00 ⚪+0.00 | 95.06 🔴-0.53 | 84.11 🔴-0.99 | 97.59 🟢+1.96 | 84.68 ⚪-0.37 | 61.06 🔴-1.09 | 77.74 ⚪-0.01 |
| vi_vtb | 96.61 🟢+5.16 | 99.81 🟢+0.94 | 96.61 🟢+5.16 | 90.43 🟢+4.65 | 96.61 🟢+5.16 | 96.48 🟢+11.72 | 68.10 🟢+7.92 | 58.71 🟢+7.29 | 64.11 🟢+13.06 |
| wo_wtb† | 99.97 ⚪+0.04 | 94.11 ⚪+0.14 | 99.55 ⚪+0.15 | 95.10 🟢+1.06 | 93.88 🟢+1.04 | 95.93 🟢+1.78 | 81.00 🟢+4.01 | 68.53 🟢+4.96 | 72.76 🟢+6.31 |
| zh_gsd† | 97.93 🟢+3.25 | 99.40 ⚪+0.60 | 97.93 🟢+3.25 | 95.17 🟢+4.68 | 97.33 🟢+3.46 | 97.81 🟢+3.21 | 84.96 🟢+13.01 | 80.17 🟢+15.26 | 83.14 🟢+14.29 |
| zh_gsdsimp | 97.94 🟢+2.22 | 99.40 ⚪+0.30 | 97.94 🟢+2.22 | 95.11 🟢+1.98 | 97.41 🟢+2.16 | 97.82 🟢+2.17 | 84.97 🟢+3.10 | 79.81 🟢+3.16 | 83.16 🟢+3.73 |

```
Wilcoxon signed-rank over 60 treebanks: udmono vs stanza-tb
metric       n wins ties loss  mean d      W+         p  sig. wins sig. losses
Tokens      50   40   10   10   +0.30  1105.5  6.39e-06         20           2
Sentences   54   45    6    9   +4.80  1317.0  7.72e-07         31           3
Words       53   44    7    9   +0.27  1250.0  2.27e-06         30           3
UPOS        60   54    0    6   +0.13  1642.5  8.70e-08         49           4
XPOS        58   50    2    8   +0.15  1517.5  3.03e-07         42           4
UFeats      60   53    0    7   -0.08  1659.0  4.42e-08         40           3
AllTags     58   49    2    9   -0.28  1490.5  8.99e-07         41           6
Lemmas      60   58    0    2   +0.92  1711.0  4.74e-09         57           2
UAS         60   55    0    5   +2.25  1684.5  1.50e-08         51           2
LAS         59   54    1    5   +2.47  1639.0  1.29e-08         52           2
CLAS        60   55    0    5   +3.00  1685.0  1.47e-08         51           3
MLAS        60   53    0    7   +2.56  1665.0  3.44e-08         50           4
BLEX        60   56    0    4   +3.40  1704.0  6.45e-09         53           3
```

**By whether Stanza has a transformer for the treebank** (mean Δ, ours − Stanza `tb`):

| Stanza model | Treebanks | Sentences | UPOS | Lemmas | LAS | MLAS | BLEX |
|---|---|---|---|---|---|---|---|
| transformer | 36 | +4.63 | +0.82 | +1.61 | +2.04 | +2.38 | +3.37 |
| none (†) | 24 | +5.04 | −0.92 | −0.11 | +3.11 | +2.82 | +3.44 |
| none (†), without cop_scriptorium and kk_ktb | 22 | +6.21 | +2.18 | +2.16 | +7.66 | +8.83 | +9.12 |

Significant losses:
- **cop_scriptorium and kk_ktb:** everything from Words on (see Known limitations).
- **mt_mudt:** UPOS, MLAS and BLEX. Stanza uses MaltBERTa there.
- **ur_udtb:** tagging. Stanza uses MuRIL-large there.
- **la_perseus:** Sentences −1.11 and Words −0.51, while LAS is +12.70.
- **tr_imst:** Tokens −0.21.

**Against Stanza `default_accurate` and `default`** (summary lines only):
- Stanza 1.15 crashes on two of these runs (`KeyError` on a tag): `default_accurate` on ja_gsdluw and `default` on
  el_gud.
- grc_proiel, and ja_gsd for `default_accurate`, have no `default*` output.

```
default_accurate:
metric       n wins ties loss  mean d      W+         p  sig. wins sig. losses
UPOS        57   51    0    6   +1.27  1487.0  1.57e-07         49           4
Lemmas      57   55    0    2   +1.44  1540.0  1.47e-08         50           2
LAS         56   51    1    5   +4.48  1473.0  3.76e-08         49           2
MLAS        57   51    0    6   +7.38  1510.0  5.74e-08         48           4
BLEX        57   53    0    4   +5.58  1532.0  2.13e-08         50           3
default:
metric       n wins ties loss  mean d      W+         p  sig. wins sig. losses
UPOS        58   56    0    2   +2.10  1598.0  9.20e-09         55           2
Lemmas      58   56    0    2   +2.13  1597.0  9.63e-09         52           2
LAS         58   56    0    2   +7.15  1598.0  9.20e-09         56           2
MLAS        58   56    0    2  +10.59  1599.0  8.79e-09         55           2
BLEX        58   56    0    2   +8.72  1598.0  9.20e-09         56           2
```

## Speed

Tokens/s on UD 2.18 test raw text, excluding model loading (GH200; CPU = 8 Grace threads).

On GPU we are faster than:
- Stanza `tb` on 58/60 treebanks (median 1.8×). The exceptions are lzh_kyoto and got_proiel.
- Stanza `default` on 53/58.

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
| lzh_kyoto | 2210 | 4869 | 3016 | 3426 | none |
| sa_vedic | 2775 | 2370 | 1473 | 1762 | none |
| fi_ftb | 2428 | 1626 | 856 | 1004 | TurkuNLP/bert-base-finnish-cased-v1 |
| pcm_nsc | 4536 | 2928 | 1771 | 2352 | none |
| ja_gsdluw | 4373 | 3366 | — | 2024 | rinna/japanese-roberta-base |
| it_postwita | 3049 | 1596 | 880 | 1034 | dbmdz/electra-base-italian-xxl-cased-discriminator |
| hbo_ptnk | 1748 | 418 | 322 | 528 | none |
| ko_gsd | 3374 | 1335 | 1708 | 2245 | none |
| got_proiel | 1749 | 1619 | 1457 | 2266 | none |
| th_tud | 3420 | 2133 | 1581 | 1897 | airesearch/wangchanberta-base-att-spm-uncased |
| sme_giella | 2607 | 1041 | 1041 | 1638 | none |
| ka_glc | 2827 | 663 | 663 | 868 | xlm-roberta-large |
| cop_scriptorium | 1234 | 855 | 667 | 1083 | none |
| cy_ccg | 2585 | 1522 | 1536 | 2462 | none |
| la_perseus | 1887 | 1087 | 1196 | 1313 | none |
| el_gud | 3093 | — | 1438 | 1363 | nlpaueb/bert-base-greek-uncased-v1 |
| qaf_arabizi | 1509 | 677 | 615 | 967 | none |
| gl_treegal | 2841 | 871 | 880 | 971 | none |
| lt_hse | 948 | 664 | 664 | 657 | none |
| kk_ktb | 2358 | 1405 | 1278 | 1846 | none |

| TB (CPU) | udmono CPU | Stanza default CPU | Stanza accurate CPU | Stanza tb CPU |
|---|---|---|---|---|
| fr_gsd | 222 | 208 | 17 | 17 |
| en_ewt | 129 | 168 | 48 | 45 |
| fi_tdt | 177 | 159 | 35 | 39 |

### Package benchmark (`tests/bench.py`, job 3110287)

Setup:
- the released packs, 10 treebanks loaded together in one `Pipeline`;
- raw text in: the first 50,000 characters of each test set on GPU, 20,000 on CPU;
- GPU: one GH200. CPU: `CUDA_VISIBLE_DEVICES=` with 8 Grace threads.

| | GPU | CPU (8 threads) |
|---|---|---|
| Tokens/s, median (range) | 4,926 (3,517–6,687) | 198 (154–237) |
| First load (shared encoder + first pack) | 12.7 s | 12.0 s |
| Each further treebank | 1.0 s | 0.8 s |
| Memory with 10 treebanks loaded | 3.8 GB GPU allocated (4.9 GB peak while parsing); 3.2 GB RAM | 6.0 GB RAM peak |

All 40 stage-1 packs load together in 149 s and take 8.7 GB of GPU memory (`roihu/export_packs.sbatch`).
