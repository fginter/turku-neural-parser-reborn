# Lemma research: state of play (handoff, 2026-12-02)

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

## Running
- **Cross-treebank veto simulation:** array 3636815 (188 treebanks, released r218 parsers).
  - Output: `runs/lemma_topk/r218/<code>/{orig.tsv,veto.json,topk.log}`.
  - Logs: `logs/udmono_veto_sim_3636815_*.out`.
  - Next: aggregate. Report the best global setting, per-treebank dev choice with a minimum margin (default off), and
    the treebanks that get hurt.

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
