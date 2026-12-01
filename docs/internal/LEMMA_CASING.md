# Plan: case-robust lemmatization, and the decoder after it (owner-requested, 2026-11-30, updated 2026-12-01)

The owner asked for this change. It reverses one DESIGN.md decision ("copy-lowercased replaces a casing
head"). Record the reversal and the numbers in DESIGN.md when done. Work on a branch, one step at a time,
and show the numbers after each step before starting the next.

## Problem

The lemmatizer makes many errors on all-caps and title-case text, and on capitalized forms with rare
capitals: `Öitä!` gets a wrong lemma while `öitä!` → `yö` is right.

## Diagnosis

1. **Parser training has no case augmentation.** Only the segmenter's `segment.augment` perturbs case;
   `train.py` never does.
2. **The lowercase-copy channel learns one pattern:** lowercase the first character at the first output step,
   then copy as-is. All-caps input gives `tALO`/`TALO`. `Öitä` → `yö` needs generate `y` and then a lowercase
   copy at step 2, a pattern it has barely seen.
3. **The decoder treats case as content.** `Ö` has its own sparse (possibly UNK) embedding, so the char
   BiGRU sees a near-unknown word. Output-side capitals are equally sparse.
4. **The context vector and tags degrade on all-caps,** because XLM-R segments it into very different
   subwords. Wrong PROPN tags push the decoder to keep the case.

Augmentation alone only helps words whose other case variants occur in training. The decoder has to be
case-invariant by construction, so that unseen words also work.

## Steps

### Step 0: measurement first (no change to the model)
- Build stress versions of the dev sets for fi_tdt, en_ewt, de_gsd, tr_imst, el_gdt, ga_idt: (a) the whole
  text uppercased, (b) title-cased. Transform the token forms, word forms and `# text` consistently; **keep
  the gold lemmas, tags and trees unchanged**.
- Score the current models with the official scorer on normal, upper and title variants, and report
  Lemmas, UPOS, UFeats, LAS and BLEX.
- Make it a permanent check (part of `roihu/gate.sbatch`, or a separate `case-stress` job).

### Step 1: case-invariant decoder input
- **Lowercase character by character** and concatenate the pieces; a piece may be more than one code point
  (`İ` → `i` + U+0307). **No 1:1 alignment between the original and lowercased string is needed:** the decoder
  input simply *is* the lowercased string, and anything that doesn't copy gets generated.
  - Greek final sigma inside that loop: a `Σ` at the end of a word → `ς` (this reproduces whole-string `str.lower()`).
  - **Don't use `str.casefold()`** (`ß`→`ss`, `ς`→`σ`): it's for comparison, not for generating lemmas.
- Per input code point: `emb(lowercased char) + emb_cat(general category) + emb_script(script)`, where
  **category and script come from the original character the piece came from** (after lowercasing everything is `Ll`).
  - General category (`Lu`, `Ll`, `Lt`, `Lo`, `Mn`, `Nd`, `P*`, `S*`, `Z*`, …) replaces a hand-made case flag.
    It covers title-case digraphs (`Lt`) and uncased scripts (`Lo`).
  - Script (Latin, Cyrillic, Greek, Han, …) mainly helps unseen characters, which today are just UNK.
  - Cache the `unicodedata` lookups per character.
- **Don't** add an as-is character embedding: it brings back the sparse `Ö` problem.
- Turkish/Azerbaijani: with default lowercasing, all-caps `I` → `i` while the lemma needs `ı`, so the decoder has
  to *generate* it instead of copying. That's learnable from step 3's augmented data. A tailored tr/az mapping
  (`I`→`ı`, `İ`→`i`) is an optional efficiency improvement, not a correctness requirement. Decide by the
  round-trip check below.

### Step 2: lowercase targets + casing head
- The decoder is trained on and generates the **lowercased lemma** (same lowercasing as the input).
- **Casing head:** a small classifier on [word vector ; decoder source summary] with classes relative to the
  lowercase output:
  - `lower` (yö);
  - `Title` (Helsinki; German common nouns are learned per treebank);
  - `UPPER` (NATO);
  - `form`: apply the form's per-character case pattern when the lengths match (iPhone; Irish `hÉireann`).
- **Restoration:** apply the class, then **NFC-normalize** if the treebank's lemmas are NFC. That makes Turkish
  `İ` work with default lowercasing: `i`+U+0307 → Title → `I`+U+0307 → NFC → `İ`.
- **Round-trip check per treebank, before training, over all 188:** for every gold lemma, does
  `NFC(restore(lower(lemma), class))` reproduce it exactly for some class? Gold class = the first class that
  does. Report per treebank: the class distribution and the share with no reproducing class. Where that share is
  noticeably above ~0.1%, inspect the failures before training. That's how you find languages where default
  lowercasing is wrong (tr/az, lt, …) without keeping a manual list. Examples with no reproducing class keep their
  original-case target.
- Context-free mode (no word vector) must still work: the casing head then uses the null vector + source summary.

### Step 3: case augmentation in parser training
- Per training sentence, with small probability (start with 5% all-caps and 5% title case): transform the
  token forms, word forms, MWT expansion targets and the reconstructed text consistently. Leave lemmas, tags
  and trees gold.
- This makes the encoder/LoRA, tags, parses and the casing head robust to all-caps and title-case input, and
  teaches PROPN-in-all-caps → Title.
- Traps: German `ß` uppercases to `SS` (length change; keep the form-to-word alignment intact); Greek all-caps
  normally drops accents (for el/grc, also strip the accents in the uppercased variant).

### Step 4: evaluate and decide
- Normal dev sets: no regression beyond seed noise (mean Lemmas/BLEX change ≥ −0.1 over the gate treebanks).
- Stress sets: large improvement expected on Lemmas, and on UPOS/LAS through step 3.
- Run `roihu/gate.sbatch` (must print GATE PASS) before merging to main.
- Record the results and the reversal of the old decision in DESIGN.md Findings.

### Step 5: NFD decomposition of the decoder's characters (ko, grc first)
- Decompose the input and target characters (NFD) inside the decoder only, and recompose (NFC) the output.
  The pipeline's output forms stay byte-faithful, since this only touches the lemma decoder.
- **Korean:** UD Korean lemmas are morpheme sequences (`했다` → `하+였+다`), which split one Hangul syllable into
  different syllables. In jamo (NFD) this becomes nearly concatenative (`ㅎㅐㅆ` → `ㅎㅏ + ㅇㅕㅆ`).
  ko_kaist (95.16) and ko_gsd (95.40) are among the weakest large treebanks on Lemmas.
- **Polytonic Greek:** precomposed characters (`ᾅ`) are sparse; decomposed, they share the base letter.
  grc_perseus (90.19) is the weakest large treebank.
- Then check vi and the other heavily accented scripts. Keep NFD only where it helps; it can be a per-script rule
  (Hangul, Greek), applied automatically, not a per-treebank setting.

### Step 6: transformer decoder comparison (only after steps 1–5)
- **Motivation:** among treebanks with ≥3000 training sentences, the weakest on Lemmas are mostly ones where
  the lemma is not a near-copy of the form: grc_perseus 90.19, orv_* 93.2–94.9 (normalized spelling), sa_vedic
  94.91 (sandhi), ko_* 95.2–95.4, ar_padt 96.14 (vocalized lemmas). The bottom of the full table is all tiny
  treebanks (17–150 training sentences); that's data, not architecture.
  Note: Lemmas F1 is capped by Words F1. Look at Lemmas relative to Words (e.g. tr_boun Words 96.58) to
  separate lemmatization from segmentation errors.
- **Candidate:** a small transformer encoder-decoder over the same case-invariant (and NFD where adopted) input,
  with the same conditioning (context vector, optional tags) and the pointer-generator copy via one
  cross-attention head. Training gets teacher forcing in parallel over time steps (no Python loop).
- **Comparison set:** ar_padt, orv_torot, sa_vedic, ko_kaist, grc_perseus (the rewriting languages), fi_tdt and
  en_ewt (controls), plus one small treebank (a few hundred training sentences), 2 seeds each.
- **Decision:**
  - wins on the rewriting languages and ties elsewhere, including the small one → switch everywhere;
  - loses on the small treebank → keep the GRU as default; use the transformer only above a training-size
    threshold, set automatically from the data, not chosen per language;
  - no clear win → keep the GRU, and record the result in DESIGN.md.

## Notes
- Models trained before this change won't load with the new decoder: bump the pack format/version and keep
  the release models (`ud2.18-v1`) loadable, or retrain everything in the next release.
- The lexicon training path (removed in e0226f2) becomes more attractive afterwards, since context-free mode
  will be case-invariant too. Not part of this change.
