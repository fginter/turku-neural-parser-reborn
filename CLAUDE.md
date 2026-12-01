# udmono — instructions for Claude Code

A monolithic Universal Dependencies pipeline: one model goes from raw text to CoNLL-U, doing sentence
splitting, tokenization, MWT expansion, UPOS/XPOS/FEATS, lemmas and basic dependency trees. It succeeds
the retired Turku neural parser and the unmaintained Trankit. **This is an infrastructure project, not
research.** The goal is ≥ Trankit on almost every treebank and metric, plus long-term maintainability.
Read DESIGN.md before changing architecture; the decisions there are settled unless the owner says otherwise.

## Rules
- No model ablations or hyperparameter sweeps unless asked. One frozen recipe; scale steps by data size.
- Keep third-party dependencies minimal: torch, `transformers>=5`, peft, tokenizers, safetensors, numpy.
  `transformers>=5` is allowed throughout, including at runtime (owner decision 2026-11-14, see DESIGN.md
  "Dependencies"); encoder access stays behind `UDModel.encode()`.
- Fast attention comes from torch (`F.scaled_dot_product_attention` / FlexAttention). Never add flash-attn or custom kernels.
- Output must be valid CoNLL-U and byte-faithful to the input text (`# text`, SpaceAfter, token forms).
- Evaluate only with the vendored official script `udmono/conll18_ud_eval.py`; don't modify it.
- Before any training change is considered done: `python tests/test_mst.py` passes, and the overfit test
  (`tests/run_tests.sh <UD_French-GSD dir>`) still reaches near-100% on training data.
- When you learn something durable (tokenizer quirks, throughput, failure modes), add it to DESIGN.md under "Findings".

## Stages
1. **Now:** sentence level, gold tokens, `transformers` + `peft`; fi_tdt, en_ewt, fr_gsd (UD 2.5).
   Gate: clearly ≥ Trankit (Trankit's numbers are raw-text, so stage 1 must beat them comfortably).
2. Raw text: character-level token/sentence/MWT head, overlapping windows snapped to sentence boundaries,
   junk guards, noise augmentation. Gate: ≥ Trankit raw-text scores.
3. All treebanks via a Slurm array with an automatic regression gate. (The pure-torch encoder port is dropped:
   `transformers>=5` stays as a runtime dependency.)

## Layout
- `udmono/conllu.py` reader/writer · `data.py` vocabs, subword alignment, featurization · `decoder.py` char
  seq2seq with copy (lemmas + MWT expansion) · `model.py` the model · `mst.py` Chu–Liu–Edmonds ·
  `train.py` / `seg_train.py` training CLIs · `pipeline.py` / `cli.py` / `api.py` inference · `packs.py` model
  packs and sources (directory, Hub, URL) · `precision.py` bf16/fp32 · `demo.py` / `render.py` web demo ·
  `roihu/` Slurm scripts · `deploy/rahti/` container · `notebooks/` Colab · `tests/`.
- User docs: `README.md`, `docs/QUICKSTART.md`, `docs/TRAINING.md`, `docs/DEPLOY.md`, `docs/PACKS.md`.

## Running on Roihu (CSC)
- `BASE=/scratch/project_2000539/filip/tnpp-reborn`; code in `$BASE/turku-neural-parser-reborn`;
  venv `$BASE/venv` built on `module load python-pytorch` (see `roihu/setup.sh`). Both scripts default to this `BASE`.
- Claude runs inside CSC's `roihu-agent-env` Apptainer container with `$BASE` bind-mounted at the same host path,
  so paths match inside and outside. In the container, modules/the venv may not work; do venv/pip setup from a normal shell.
- Slurm is not available from the container shell. From Claude, use only the slurm MCP tools: `launch_job`
  (sbatch with only a script path: no extra args, no env overrides, no cwd control), `my_jobs`, `job_history`,
  `batch_script`, `cancel_job`, `sinfo`. Anything else (`scontrol`, `srun`, interactive jobs): ask the user.
- Jobs: `--partition=gpumedium --gres=gpu:gh200:1` (GH200 = aarch64), also for CPU-only work: never submit to the
  CPU partitions (small, medium, large, longrun, test).
- Compute nodes have internet access (HF downloads at runtime are fine); `HF_HOME=$BASE/hf_cache`.
- Queue limit is about 200 jobs, so don't throttle arrays needlessly.
- Train: `roihu/release218.sbatch` (segmenter, parser, raw-text eval per treebank); `--chdir` is the code dir,
  logs in `logs/`, runs in `$BASE/runs/xlm-roberta-large/<code>_r218_{seg,parser,raw}/`.
- Before merging a change to `udmono/` into main: `roihu/gate.sbatch` must print GATE PASS (~25 min). Before a
  model release or a pack-format change: `roihu/gate_release.sbatch` must print RELEASE GATE PASS (~70 min).
- Never run training or heavy evaluation on a login node; use Slurm. Quick CPU tests are fine.

## Owner preferences
Terse, technically precise communication. In debugging, one actionable step at a time.
