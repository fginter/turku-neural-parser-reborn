# Baselines and comparison protocol

Written 2026-11-14 from a literature and web search. This file lists **what** to compare against and
**how**. It deliberately contains no scores: every number in a results table must be pulled from the
primary source listed here, with the source recorded next to it (see Rules).

## 1. Primary comparison: UD 2.5, raw text (the headline table for the NAACL demo)

Trankit is still the strongest *released* raw-text-to-CoNLL-U pipeline across UD. It published raw-text
results on 90 UD 2.5 treebanks (56 languages). The repo was last pushed in Oct 2024 (minor update Jul 2025),
so it is effectively frozen. The headline claim is "≥ Trankit on X of 90 treebanks".

| System | Version / data | Where its numbers are | Notes |
|---|---|---|---|
| Trankit base | XLM-R base, UD 2.5, raw text | Trankit docs, performance page (trankit.readthedocs.io), and Nguyen et al., EACL 2021 demos (aclanthology.org/2021.eacl-demos.10) | default Trankit |
| Trankit large | XLM-R large, UD 2.5 | Trankit docs (large models) | DESIGN.md already quotes fi_tdt numbers; **add their source** |
| Stanza 1.0/1.1 | UD 2.5, raw text | stanfordnlp.github.io/stanza → "Past Performance 1.0" | the UD 2.5-era Stanza; compare as-is |
| UDPipe 1 | `udpipe-ud2.5-191206` models | ufal.mff.cuni.cz/udpipe/1/models (UD 2.5 models, performance tables) | raw-text tokenization included |

Protocol:
- Input: the raw test text from the UD 2.5 release (`*-ud-test.txt`). No gold tokens or sentences.
- Scoring: only the vendored `udmono/conll18_ud_eval.py`. Report Tokens, Sentences, Words, UPOS, XPOS,
  UFeats, AllTags, Lemmas, UAS, LAS, CLAS, MLAS, BLEX (F1).
- Our models: trained on UD 2.5 train/dev only. Test sets are run once, at the end. All decisions on dev.
- Treebanks with no dev set or tiny train sets: use the automatic carve-dev-from-train fallback; list
  which ones in the table footnotes.
- Sanity check before trusting published numbers: rerun Trankit (pinned old `transformers`, see the
  Trankit README on its compatibility issue) on fi_tdt, en_ewt, fr_gsd raw test text and score it with
  our eval script. If the result differs by >0.3 from the published numbers, investigate before building the table.

## 2. Secondary comparison: current tools (related work, plus a small table if time allows)

**Rule: never evaluate a model on test data from a different UD version than it was trained on.**
Splits change between releases, so a model trained on a newer UD may have seen sentences in an older test
set. Compare each tool only on its own UD version, and train ours on the same version for that table.

| System | Status (Nov 2026) | Version | What to do |
|---|---|---|---|
| Stanza `default_accurate` | maintained (1.11.x, 2026) | trained on UD 2.12 (per Stanza "available models" page) | Use the `default_accurate` package, which uses transformers where available, not the default BiLSTM models. Optional table: ours vs Stanza on UD 2.12 test for ~6 treebanks |
| UDPipe 2 | prototype; mostly used via the LINDAT REST service; CC BY-NC-SA models | latest models: UD 2.15 (2024-11-21); earlier 2.12 (mBERT/RobeCzech) | Per-treebank performance is on the UDPipe 2 models page. Optional table at UD 2.15 |
| UDPipe 3 | "in development" on ufal.mff.cuni.cz/udpipe (C++, libtensorflow); no release or numbers found | — | Ask Dan Zeman for status. Mention as forthcoming if confirmed |
| HPLT 3.0 GPT-BERT UD parsers | released, Apache-2.0, HF collection `HPLT/ud-parsers` (~49 models), one monolingual encoder per language | mostly UD 2.13 (ka 2.15, th and ar 2.17) | Model cards mention POS, lemma and parsing, but **no tokenization or sentence splitting** (word-level input), so this is not a raw-text pipeline. HPLT 3.0 paper (arXiv 2511.01066; LREC 2026) Table 4 compares mBERT / XLM-R / mmBERT / GPT-BERT on AllTags, lemma accuracy and LAS. **Extract it for overlapping languages** and compare against our gold-tokenization numbers; matching the UD version needs a UD 2.13 run. Likely the strongest per-language competitor on parsing accuracy |
| Fine-tuned LLM parsers | research (Matsuda et al., IWPT 2025, aclanthology.org/2025.iwpt-1.2) | UD 2.15, 17 languages, 8B-class models, simplified CoNLL-U output | Related work. Expect reviewers to ask "why not an LLM": the answer is throughput and cost per token, plus official raw-text evaluation. One comparison row on a shared language if cheap |
| MaChAmp | training toolkit, not a released pipeline | — | Related work. Note van der Goot (Findings EACL 2024): XLM-R-large underperformed mBERT on *tokenization*; check our stage-2 segmentation numbers against this |

Not comparable (cite at most): UniDive 2025 morpho-syntactic parsing shared task (different
representation; its best system used Stanza for tokenization); single-language systems (LatinPipe, Thai TUD, etc.).

### Status (2026-11-14)
- **Trankit (UD 2.5):** rerun ourselves on all 90 treebanks (large and base; fi_tdt within 0.01 of the published
  numbers). Ours vs Trankit-large on 28 treebanks: 0 significant losses on any tagging or parsing metric.
- **Stanza:** run ourselves, **Stanza 1.15 on UD 2.18** (its training data), configurations `default`,
  `default_accurate` and treebank-matched `tb`; our models retrained on UD 2.18 for this table. Results and
  protocol in DESIGN.md Findings.
- **UDPipe 2:** no models newer than UD 2.15 exist, so we cite the published 2.15 numbers (`baselines/udpipe2_ud215.tsv`,
  source in the file) with a version caveat; no runs of our own.
- **HPLT 3.0:** paper numbers only (`baselines/hplt_ud213.tsv`, Table 4 of arXiv 2511.01066); compared against our
  gold-tokenization numbers, versions differ (UD 2.13 vs ours).
- Stanza 1.0 (UD 2.5) and UDPipe 2 (UD 2.6) published numbers are in `baselines/` for related work.

## 3. Rules for every results table
- Each number carries: source (URL plus table or page), UD version, input setting (raw or gold tokens),
  and model size (base or large).
- Trankit: report both base and large, and say which is the headline. Base is Trankit's default.
- Stanza: say which package (`default_accurate` vs default).
- Add a license column for released models: UDPipe models CC BY-NC-SA; HPLT Apache-2.0; Trankit and Stanza:
  verify model licenses; ours: Apache-2.0 (with a note on treebank licenses).
- Speed: report tokens/s on GPU and on CPU (8 threads), same input, with hardware stated.

## 4. Tasks for Claude Code
1. `baselines/` directory with TSVs: `trankit_base_ud25.tsv`, `trankit_large_ud25.tsv`, `stanza_ud25.tsv`,
   `udpipe1_ud25.tsv`. Columns: treebank, system, version, all CoNLL18 metrics, source. Pull from the sources
   above; don't retype from memory.
2. `tools/compare_baselines.py`: read our `runs/*/*/scores.json` plus the TSVs and emit a markdown table,
   "≥ baseline on X of N" counts per metric, and the list of treebanks where we are >1 LAS below.
3. The Trankit reproduction sanity check from section 1.
4. `baselines/hplt_ud213.tsv` from HPLT 3.0 Table 4 (with source), for the related-work comparison.
5. Optional: the secondary tables (Stanza at UD 2.12, UDPipe 2 at UD 2.15), only after the UD 2.5 table is done.
