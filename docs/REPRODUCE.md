# Reproducing a release

How the UD 2.18 models were built, end to end, on Roihu (CSC; GH200 GPUs, Slurm). Paths use
`BASE=/scratch/project_2000539/filip/tnpp-reborn`. Elsewhere, change `BASE` and the `#SBATCH` account and
partition lines.

## 1. Environment

```bash
bash roihu/setup.sh          # venv over `module load python-pytorch`, pip install -e .
```

The base encoder (`FacebookAI/xlm-roberta-large`) is downloaded to `HF_HOME=$BASE/hf_cache` on first use.

## 2. Data: a full UD release

```bash
bash roihu/setup_ud_release.sh 2.18                 # every UD_* repo at tag r2.18, train parts merged, *.txt made
python3 tools/ud_inventory.py $BASE/data/ud-2.18/ud-treebanks-v2.18 > $BASE/data/ud-2.18/inventory.tsv
python3 tools/carve_dev.py $BASE/data/ud-2.18/ud-treebanks-v2.18 $BASE/data/ud-2.18/prep
```

- **`setup_ud_release.sh`:**
  - Clones from GitHub, because the LINDAT release archive was unavailable.
  - `*.txt` comes from UD's own `conllu_to_text.pl`. On UD 2.5 the result was byte-identical to the release for
    83 of 84 files.
  - A repo without the tag is not part of that release.
- **`ud_inventory.py`:** one row per treebank with split sizes, the share of withheld forms (`_`), license,
  genres and lemma/feature annotation types. It is used to choose the release set.
- **`carve_dev.py`:**
  - Treebanks with a dev split are symlinked unchanged.
  - Treebanks without one get a dev split taken from train: every k-th document (or chunk of up to 20
    sentences), spread through the file, about 10% and at most 1000 sentences.
  - Their `.txt` files are regenerated, and `CARVED.txt` records what was done.
  - Dev is used only for checkpoint selection and reported dev scores. Test is never touched.
  - Run it with the system `python3` and no modules loaded. The containerized venv's perl lacks `open.pm`, which
    `conllu_to_text.pl` needs; the script checks this before writing anything.

**Release set:** every treebank with a train split, except those whose train forms are withheld (`_`). For UD 2.18
that is 188 treebanks, listed largest first in `roihu/release218.txt`.

## 3. Training

One Slurm task per treebank runs:
1. the segmenter;
2. the parser;
3. raw-text evaluation on dev and test.

```bash
sbatch roihu/release218.sbatch        # array over roihu/release218.txt
bash tools/check_build.sh roihu/release218.txt r218    # MISSING lines + the --array= to resubmit
```

- The code is the checkout the job runs in; the release models were trained at tag `release-r218`. Run a build
  from a checkout that development does not touch. Data comes from `prep/`.
- Runs go to `$BASE/runs/xlm-roberta-large/<code>_r218_{seg,parser,raw}/`.
- Tasks are resumable: a finished stage is skipped.
- Earlier builds used three dependent arrays (`aftercorr`); Slurm silently dropped dependent tasks, so the
  release uses one combined task per treebank.
- **Cost:** a treebank takes 0.4–2.8 GPU hours (largest: cs_pdtc, ru_syntagrus). The 40 largest-plus-comparison
  treebanks took about 46 GPU hours.
- **Submit limit:** the per-user limit refused a 188-task array; submit slices (`sbatch --array=1-64 ...`).
- The release was built in three stages: 40 treebanks (the comparison set), 20 stress cases (carved dev, tiny
  train, no-space scripts, historical, spoken), then the remaining 128. Run names are the same, so any later
  submission skips finished treebanks.

### Before changing the recipe

- `python tests/test_mst.py` must pass.
- `tests/run_tests.sh <UD_French-GSD dir>` (overfit to near 100%) must pass.
- `roihu/gate.sbatch` must print `GATE PASS`. It covers the unit tests, overfit, byte-identical output against
  the release build on 11 treebanks, packs, torture, input formats, the package test and loading all packs.

## 4. Packs

```bash
bash tools/export_packs.sh roihu/release218.txt r218 $BASE/packs/r218 $BASE/data/ud-2.18/prep
sbatch roihu/export_packs.sbatch     # the same as a job, + tests/test_packs.py (PACKS PASS) and loading all packs
```

See `docs/PACKS.md`.

## 5. Evaluation against Stanza

```bash
bash roihu/setup_ud218_stanza.sh             # once: Stanza venv and resources index (login node)
sbatch roihu/stanza/run.sbatch                # Stanza 1.15, 3 configurations, all release treebanks (one job)
sbatch roihu/compare_stanza.sbatch            # STANZA_LOG=<its log>: paired bootstrap, tables, speed
```

This writes `$BASE/runs/signif/r188_{tb,default_accurate,default}/table.{md,html,tex}` and `r188.speed.md`. The
method is in `docs/internal/COMPARISON.md`.
