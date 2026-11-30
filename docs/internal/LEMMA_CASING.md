# Plan: case-robust lemmatization (owner-requested change, 2026-11-30)

The owner asked for this change. It reverses one DESIGN.md decision ("copy-lowercased replaces a casing
head"). Record the reversal and the numbers in DESIGN.md when done.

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

## Plan, in order

### Step 0: measurement first (no code change to the model)
- Build stress versions of the dev sets for fi_tdt, en_ewt, de_gsd, tr_imst, el_gdt, ga_idt: (a) the whole
  text uppercased, (b) title-cased. Transform the token forms, word forms and `# text` consistently; **keep
  the gold lemmas, tags and trees unchanged**.
- Score the current models with the official scorer on normal, upper and title variants, and report
  Lemmas, UPOS, UFeats, LAS and BLEX.
- Make this a permanent check (e.g. part of `roihu/gate.sbatch`, or a separate `case-stress` job). It's the
  yardstick for everything below.

### Step 1: case-invariant decoder input
- Per source character, input = `emb(lower(c)) + emb_cat(unicode_general_category(c)) + emb_script(script(c))`.
  - The lexical embedding table holds lowercase characters only.
  - General category (`Lu`, `Ll`, `Lt`, `Lo`, `Mn`, `Nd`, `P*`, `S*`, `Z*`, …) replaces a hand-made case
    flag. It covers title-case digraphs (`Lt`) and uncased scripts (`Lo`).
  - Script (Latin, Cyrillic, Greek, Han, …) mainly helps unseen characters, which today are just UNK.
  - Cache the `unicodedata` lookups per character.
- **Don't** add an as-is character embedding: it brings back the sparse `Ö` problem.
- Lowercasing: use whole-string `str.lower()` when it preserves the length (this gives the Greek final sigma
  `ς` right). Otherwise per character, with the existing 1:1 fallback. Use a language-specific mapping for
  tr/az (`I`→`ı`, `İ`→`i`).

### Step 2: lowercase targets + casing head
- The decoder is trained on and generates the **lowercased lemma** (same lowercasing rules as the input).
- **Casing head:** a small classifier on [word vector ; decoder source summary] with classes relative to the
  lowercase output:
  - `lower` (yö);
  - `Title` (Helsinki; German common nouns are learned per treebank);
  - `UPPER` (NATO);
  - `form`: apply the form's per-character case pattern when the lengths match (iPhone; Irish mutations
    `hÉireann`).
  - Gold class = the first one that reproduces the gold lemma exactly. If none does, keep the original-case
    target for that example, count how often that happens and report it per treebank.
- **Check the class distribution per treebank before training:** if `form` or "none" is more than a fraction
  of a percent anywhere, inspect those cases first.
- Context-free mode (no word vector) must still work: the casing head then uses the null vector + source summary.

### Step 3: case augmentation in parser training
- Per training sentence, with small probability (start with 5% all-caps and 5% title case): transform the
  token forms, word forms, MWT expansion targets and the reconstructed text consistently. Leave lemmas, tags
  and trees gold.
- This makes the encoder/LoRA, tags, parses and the casing head robust to all-caps and title-case input, and
  teaches PROPN-in-all-caps → Title.
- Handle the traps: German `ß` uppercases to `SS` (length change; leave the form-to-word alignment intact);
  Greek all-caps normally drops accents (consider also stripping accents in the uppercased variant for el/grc).

### Step 4: evaluate and decide
- Normal dev sets: no regression beyond seed noise (mean Lemmas/BLEX change ≥ −0.1 over the gate treebanks).
- Stress sets: large improvement expected on Lemmas, and on UPOS/LAS through step 3.
- Run `roihu/gate.sbatch` (must print GATE PASS) before merging to main.
- Record the results and the reversal of the old decision in DESIGN.md Findings.

### Step 5 (optional, only if grc or vi still look weak): NFD decomposition
Represent a character as base letter + combining marks (`ᾅ` shares with `α`). Potentially large for polytonic
Greek and Vietnamese, where precomposed characters are sparse.

## Notes
- Models trained before this change won't load with the new decoder: bump the pack format/version and keep
  the release models (`ud2.18-v1`) loadable, or retrain everything in the next release.
- The lexicon training path (removed in e0226f2) becomes more attractive afterwards, since context-free mode
  will be case-invariant too. Not part of this change.
