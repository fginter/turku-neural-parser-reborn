# Lemma research: state of play (handoff, updated 2026-12-02 evening)

A separate track from the udmono system-demo paper; planned as an ARR linguistics-track paper. Branch `lemma-topk`
(worktree `$BASE/wt/lemma-topk`, from `lemma-lower`). `BASE=/scratch/project_2000539/filip/tnpp-reborn`.

## Scope split (owner decision 2026-12-02)
- **Demo paper / udmono system:**
  - casing augmentation (on main);
  - lemma-lower (lowercase decoder + Unicode category/script embeddings + casing head; branch `lemma-lower`, to be
    merged; needs the release gate and new packs);
  - top-K decoding with a TRAIN-lemma veto (below), with a per-treebank setting chosen on dev.
- **Lemma paper (this track):**
  - XLM-R MLM scoring;
  - ByT5;
  - web-crawl lexicons;
  - anything beyond the train-lemma veto.
- **Principle:** language-independent rules only (100+ languages, 188 treebanks); no POS- or language-specific hacks.
  Example: a "no veto on PROPN" rule was rejected.

## Branches and tools
- **`lemma-lower`:** case-invariant lemma decoder (`udmono/casing.py`, `decoder.py`). Gate PASS 3619867.
  - Test models are in `runs/lemma_lower/{fi_tdt,en_ewt,fr_gsd,de_gsd,tr_imst}_parser`.
  - Local packs are in `packs/lemma_lower/`.
- **`lemma-topk`:**
  - `tools/lemma_topk.py`: beam top-K of udmono's own lemma decoder (decoder call intercepted, `udmono/` untouched).
    It writes `orig.tsv` (form, gold, upos, feats, unseen, rank, then one `lemma:score` per column).
  - `tools/veto_sim.py`: veto simulation. Boundary markers are detected from train. Checks: whole / all / last / first.
  - `tools/mlm_diag.py`: XLM-R MLM scoring of the candidates.
  - Slurm scripts: `roihu/lemma_topk.sbatch`, `roihu/mlm_diag.sbatch`, `roihu/veto_array.sbatch`.
- **`byt5-lemma`:** `tools/byt5_lemma.py`, a ByT5-base seq2seq lemmatizer. DROPPED for the system (too slow for CPU);
  kept as a comparison point for the paper.
- **`lemma-veto`** (worktree `$BASE/wt/lemma-veto`, from `lemma-lower`): the real veto in udmono (below). Not merged;
  owner: stay on branches until really ready. Before a merge: `roihu/gate.sbatch`; before packs: release gate.

## Results so far (fi_tdt dev, predicted tags, lemma-lower model)
- **Beam recall:**

  | @1 | @2 | @3 | @5 | @10 |
  |---|---|---|---|---|
  | 97.07 | 98.51 | 98.84 | 99.13 | 99.29 |

  - Of the 536 errors: gold at rank 2 for 264, at ranks 2-5 for 376, absent from the beam for 130.
- **Score gap (nats):**
  - errors, top-1 minus gold: median 2.4;
  - correct top-1, top-1 minus 2nd: median 11.4, p10 6.2.
- **Veto, TRAIN lemmas, all compound pieces must be known:**

  | t | fixed | broken | net |
  |---|---|---|---|
  | 1 | 41 | 6 | +0.19 |
  | 2 | 60 | 15 | +0.25 |
  | 3 | 94 | 22 | +0.39 |
  | 4 | 105 | 30 | +0.41 |

  - Fixed: about 68 embarrassing errors (porko→poro, eläin#lääkin#täala, jous#ipyssy-type, halva, kauni).
  - Broken: 2 real errors (Johnu→John, Pai→Pain); the rest are meh (kaksi#kielinen, Savu#koski, puhuttu→puhua).
  - Graded ranking (more known pieces first) was rejected: it reintroduces kiinti#yö and yksi#toikkoinen.
  - Checking only the last piece lets garbage modifiers through.
- **XLM-R MLM (plain, no adapters):**
  - Context-free scoring is useless.
  - In context, each subword masked in turn: rerank with lambda 0.5 gives +0.29 (84/30).
  - It picks puku over puu, poro over porko, Johnu over John.
  - It fails on slot bias (dancea over dance) and on short colloquial forms (Ehk).
  - Its pairwise numbers are depressed by compound-split ties: '#' is stripped, so splits score identically.
  - Next: rerun excluding ties, dump scores, and simulate veto + MLM as the arbiter.
- **ByT5-base:**
  - ctx0 vs ctx8: 97.67-97.74 vs udmono 97.06; compounds +5.7. The XLM-R prefix adds nothing on orig.
  - Only raw context (ctx8) fixes porot.
  - Speed about 900 w/s on GPU.

## Cross-treebank veto simulation (done)
- Array 3636815 (188 treebanks, released r218 parsers). Output: `runs/lemma_topk/r218/<code>/{orig.tsv,veto.json,topk.log}`.

## Cross-treebank veto result (array 3636815, released r218 parsers, dev; 181 treebanks with lemmas)
- **Whole-lemma check, global, t=3:** mean +0.26 points; 111 treebanks better by >0.05, 9 worse by >0.05
  (tr_kenet, sdh_garrusi, ur_udtb, bor_bdt, tr_framenet, tr_boun, de_hdt, it_twittiro).
- **Global t:**

  | t | mean |
  |---|---|
  | 1 | +0.16 |
  | 2 | +0.23 |
  | 3 | +0.26 |
  | 4 | +0.27 |

  Hurt treebanks: 1 at t=1, 5 at t=2, 9 at t=3, 12 at t=4.
- **All-pieces vs whole:** all-pieces helps where markers are genuine: fi_tdt +0.20, et_ewt +0.09, ko_* +0.08-0.09,
  nl_* +0.05-0.06, qaf_arabizi +0.09, hu_szeged +0.04.
- **Automatic marker detection is unreliable:**
  - it picks up Arabic vowel marks;
  - it picks up the lemma `_` (= no lemma);
  - it picks up placeholders (@card@), regex junk (de_hdt), `$,` (no_bokmaal), and `-(се)` (bg_btb).
- **Bugs to fix in tools/veto_sim.py:**
  - never put the lemma `_` in the lexicon;
  - exclude combining marks from marker detection.

## DECIDED 2026-12-02: curated lemma-boundary markers (per-treebank metadata), checked by examples from train
Check "every piece known" for these; whole-lemma check everywhere else. Dev still switches the veto on or off per
treebank.

| Treebank(s) | Marker(s) | Meaning | Example |
|---|---|---|---|
| fi_tdt | `#` | compound | hoito#työ |
| et_edt | `_ = +` | compound / derivation / case-marked modifier | müügi_salong, liitu=nud, ema+de_päev |
| et_ewt | `_ =` | compound / derivation | |
| nl_alpino, nl_lassysmall | `_` | compound / particle | verkeer_ongeval, mee_delen |
| ko_gsd, ko_kaist, ko_ksl | `+` | morpheme | 단체+는 |
| hu_szeged | `+` | verbal prefix | meg+fogad |
| sv_lines | `+` | particle verb | ställa+in |
| la_ittb | `+` | fused compound | in+quantum |
| qaf_arabizi, da_ddt | `_` | word joiner in multi-word lemmas | le_coeur, blandt_andet |

Last-piece-only and first-piece-only checks: dropped. Graded ranking: rejected.

## Real veto implementation (branch `lemma-veto`, d3519dd; all dev, test sets NOT touched by owner decision)
- **Code:**
  - `udmono/lexicon.py`: `Lexicon` (known check, choice), `MARKERS` (the curated table above), `fit()`, and a CLI:
    `python -m udmono.lexicon --parser RUN --train T --dev D [--out DIR] [--json RES]`.
  - `CharDecoder.beam()`: beam search with casing restored; `UDModel.lexicon` (None = output unchanged).
  - `train.py` fits after training; `load_model` and packs load the optional `lemma_lexicon.json` (it is in PACK_FILES).
- **Rule:** greedy first. A word whose greedy lemma fails the check is re-decoded with beam K=5; take the best known
  candidate within T=3 nats of the beam's best, else keep greedy. The lemma `_` is never known.
- **Dev switch:** on iff fixed − broken >= 3 words and gain >= 0.05 points. Then `lemma_lexicon.json` (lowercased train
  lemmas, markers, k, t) is written next to the model; a stale file is removed when off.
- **Matches the simulation** within a few words (job 3643537): fi_tdt 97/17 (sim 91/15), et_edt 182/82 (179/83),
  de_hdt 465/790 (452/786). Cost about 30 s per treebank.
- **Fitted on all 188 released r218 parsers** (array 3644461, `roihu/lexicon_fit_all.sbatch`). Output:
  `runs/lemma_veto/<code>_r218/{fit.json,fit.log,lemma_lexicon.json if on}`. Released run dirs untouched.
  - 101 on, 80 off, 7 without lemmas (pro_corag te_mtg mt_mudt fo_farpahc qte_tect th_tud en_eslspok).
  - Dev gain:

    | | mean per treebank | word-weighted |
    |---|---|---|
    | per-treebank switch | +0.16 | +0.11 |
    | forced on everywhere | +0.28 (inflated by tiny devs, nmf_suansu 15 words = +13) | +0.10 |
    | dev >= 1000 words (158 tb), switch / forced | +0.175 / +0.176; median gain where on +0.18 | |

    So the switch's value is avoiding the real losses, not a higher mean.
  - Top: orv_birchbark +1.35, ota_boun +1.19, la_circse +1.04, orv_torot, myv_jr, ota_dudu, el_cretan, grc_perseus.
  - Correctly off: tr_kenet −0.31, ur_udtb −0.27, bor_bdt −0.23, tr_boun −0.12, it_twittiro −0.10, de_hdt −0.10.
  - Curated markers on: fi_tdt +0.44, qaf_arabizi +0.36, et_ewt +0.34, et_edt +0.22, nl_alpino +0.20, ko_gsd +0.13,
    nl_lassysmall +0.13, hu_szeged +0.10, ko_ksl +0.09, sv_lines +0.07. Off: ko_kaist +0.04, da_ddt +0.05 (net 5),
    la_ittb +0.02.
  - MIN_NET=3 blocks 14 tiny treebanks with positive dev gain (kk_ktb 1/0, mr_ufal 2/0, ...): intended, it is noise.
- **Dev selection is optimistic:** the dev set both decides and measures. A test run is needed for the paper; not done
  (owner: do not touch test sets for now).

## Lemma-lower on 17 treebanks (UD 2.18, one seed; all dev)
- Models: `runs/lemma_lower/<code>_parser`. The 5 first (fi_tdt en_ewt fr_gsd de_gsd tr_imst) plus 12 from array
  3642569 (`roihu/lemma_lower12.sbatch` on lemma-topk): et_edt ko_kaist nl_alpino hu_szeged tr_boun ur_udtb ar_padt
  el_gdt uk_iu ga_idt ja_gsd kk_ktb. Top-K for them: `runs/lemma_topk/lower/<code>/`; r218 upper/lower top-K:
  `runs/lemma_topk/r218/<code>/topk_case.log`.
- **Original casing vs r218: no consistent direction.** Lemmas 4 up, 5 down (et −0.12, hu −0.20, ur −0.23, ar −0.14;
  nl +0.11, tr_boun +0.19, ga +0.14); LAS ko −0.46, ur −0.36, el +0.38, uk +0.32. Within single-seed noise.
- **Casing robustness is the real gain** (lemma accuracy, dev in orig / UPPER / lower):

  | Treebank | lemma-lower | r218 (no case-aug) |
  |---|---|---|
  | hu_szeged | 97.6 / 96.1 / 96.5 | 97.8 / 30.6 / 91.9 |
  | el_gdt | 96.9 / 96.0 / 96.5 | 96.9 / 35.2 / 92.4 |
  | nl_alpino | 98.0 / 96.4 / 96.9 | 97.9 / 66.9 / 88.2 |
  | tr_boun | 95.5 / 92.3 / 95.0 | 95.2 / 68.3 / 90.5 |
  | ga_idt | 96.9 / 95.6 / 96.2 | 96.8 / 79.7 / 92.2 |
  | et_edt | 96.9 / 95.3 / 95.9 | 97.0 / 80.7 / 91.3 |
  | uk_iu | 98.6 / 97.7 / 98.0 | 98.6 / 82.9 / 95.2 |

  ko_kaist, ur_udtb, ar_padt, ja_gsd (no case): flat. This includes case-aug; there is no case-aug-only baseline for
  these 12.
- **Veto on lemma-lower** (job 3647188, `roihu/lexicon_fit_lower.sbatch`; `runs/lemma_veto/<code>_lower/`):

  | Treebank | r218: greedy → veto (fixed/broken) | lemma-lower: greedy → veto (fixed/broken) |
  |---|---|---|
  | fi_tdt | 97.22 → 97.66 (97/17) | 97.10 → 97.49 (95/24) |
  | en_ewt | 98.16 off (21/11) | 98.11 → 98.17 (25/9) |
  | fr_gsd | 99.29 off | 99.28 off |
  | de_gsd | 98.34 → 98.56 (33/6) | 98.41 → 98.52 (20/6) |
  | tr_imst | 97.44 → 97.79 (42/6) | 97.42 → 97.69 (37/9) |
  | et_edt | 97.06 → 97.28 (182/82) | 96.93 → 97.18 (206/95) |
  | ko_kaist | 95.38 off | 95.35 off |
  | nl_alpino | 97.93 → 98.13 (44/21) | 98.04 → 98.28 (42/14) |
  | hu_szeged | 97.78 → 97.88 (34/23) | 97.58 → 97.78 (33/10) |
  | tr_boun | 95.24 off (42/57) | 95.49 off (42/48) |
  | ur_udtb | 97.63 off (13/53) | 97.40 off (35/68) |
  | ar_padt | 96.31 → 96.45 (53/10) | 96.19 → 96.50 (112/18) |
  | el_gdt | 96.91 → 97.27 (40/2) | 96.94 → 97.32 (44/4) |
  | uk_iu | 98.58 → 98.73 (21/2) | 98.58 → 98.68 (15/3) |
  | ga_idt | 96.79 → 97.01 (36/14) | 96.93 → 97.14 (26/5) |
  | ja_gsd | 99.02 off | 98.95 off |
  | kk_ktb (58 dev words) | 72.41 off | 75.86 off |

  - Same on/off decision in 15 of 16 (en_ewt flips, marginal). Gains about 0.1–0.4 with either model.
  - Final accuracy, lemma-lower+veto minus r218+veto: mean −0.02 over 16 (−0.23 ur_udtb … +0.25 tr_boun): a tie.
  - **The two are complementary:** the veto fixes normally cased text, lemma-lower fixes unusual casing. Final setup
    = both.

## Training notes
- **Case-aug and steps:** no change needed. Each draw swaps a sentence for a recased copy with p=0.1 (re-drawn each
  epoch); the same tree, tags and lemmas, so only 10% of original-casing passes become variant-casing passes. Steps
  are 25·√words (2k–20k), so only treebanks at the 20k cap (about 1–2 epochs) could feel it; et_edt and ko_kaist above
  show no sign of it.
- **Cost of the r218 release run** (from the run dirs' train logs; the job logs were deleted): parser 122 GPU-h +
  segmenter 39 GPU-h, ≈ 175–185 GPU-h with overheads ≈ 35–37k BU. Longest: ru_syntagrus, de_hdt, es_ancora (about
  2.5 h each). A lemma-lower parser takes about 0.5–1.5 h.

## OPEN (owner, 2026-12-02): UD 2.18 vs 2.19
- UD 2.19 is out. Comparing udmono trained on 2.19 with Stanza trained on 2.18 is NOT fair (owner); the comparison must
  be 2.18-trained, 2.18-tested.
- Options:
  1. Paper on the r218 models + veto (fitted, no training) with lemma-lower as the 17-treebank ablation; ship 2.19
     models with the final recipe.
  2. Retrain all of 2.18 with the final setup (≈ 35k BU), then 2.19.
- Owner: "training all the models earlier was a mistake"; decision left open.
