"""Command line: input (raw text, sentences, tokenized or CoNLL-U) -> CoNLL-U.

python -m udmono.pipeline --parser DIR [--seg DIR] [--input-format text|sentences|tokenized|conllu] [--input F] [--output F]
  --comment-lines   in text format, lines starting with '# ' are metadata, not text (always on in the line formats)
  --keep LIST       conllu input: columns copied verbatim from the input, '_' included
                    (words,upos,xpos,feats,lemma,tree,deps,misc; default misc). Empty nodes (enhanced UD) are kept
                    with deps and a matching word split (words,deps), else dropped with a warning
  --encoding-errors strict (default: stop on invalid UTF-8) | replace (U+FFFD, for large unattended runs)
  --gold F          score the output against this CoNLL-U with the official script
Input/output default to stdin/stdout; progress, timing and scores go to stderr.

This is the development and build-time entry point: it runs training run directories (not packs) and is what the
release build used for the raw-text evaluation (roihu/release218.sbatch, its "TIME" and "RAW" lines are the
published speed and scores). Users run packs through `udmono parse` (cli.py), which shares run() below.
"""
import argparse
import sys
import time

import torch

from .precision import autocast
from . import conll18_ud_eval as ude
from .api import Pipeline
from .conllu import write_conllu
from .formats import FORMATS, KEEP
from .train import METRICS


def read_text(path, errors="strict"):
    """Read UTF-8 input ('-' = stdin). strict: exit with the byte offset of the first invalid sequence; replace:
    U+FFFD per bad byte, with a warning giving the count."""
    data = sys.stdin.buffer.read() if path == "-" else open(path, "rb").read()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as e:
        if errors == "strict":
            sys.exit(f"udmono: {path}: invalid UTF-8 at byte {e.start} ({data[e.start:e.start + 4]!r}); "
                     f"fix the input or use --encoding-errors replace")
        text = data.decode("utf-8", errors="replace")
        print(f"udmono: warning: {path}: {text.count(chr(0xFFFD)) - data.decode('utf-8', 'ignore').count(chr(0xFFFD))}"
              f" invalid UTF-8 byte(s) replaced by U+FFFD", file=sys.stderr)
        return text


def parse_sentences(model, aligner, sents, batch_size=64):
    """Parse token-level Sentences with a loaded parser (UDModel, Aligner) in eval mode and the device's precision."""
    model.eval()
    dev = model.device
    with torch.no_grad(), autocast(dev):
        return model.predict_sentences(sents, aligner, batch_size)


def main(argv=None):
    """python -m udmono.pipeline: see the module docstring."""
    from .cli import NO_COLOR
    ap = argparse.ArgumentParser(prog="udmono", description=__doc__.split("\n")[0], **NO_COLOR)
    ap.add_argument("--parser", required=True, help="parser model dir")
    ap.add_argument("--seg", help="segmenter model dir (needed for text and sentences input)")
    ap.add_argument("--input-format", choices=FORMATS, default="text")
    ap.add_argument("--input", default="-")
    ap.add_argument("--output", default="-")
    ap.add_argument("--comment-lines", action="store_true")
    ap.add_argument("--keep", default="misc", help=f"comma list from {','.join(KEEP)} (conllu input)")
    ap.add_argument("--encoding-errors", choices=("strict", "replace"), default="strict")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--gold")
    a = ap.parse_args(argv)
    keep = [k for k in a.keep.split(",") if k]
    if a.input_format in ("text", "sentences") and not a.seg:
        ap.error(f"--input-format {a.input_format} needs --seg")
    if set(keep) - set(KEEP):
        ap.error(f"--keep: unknown {sorted(set(keep) - set(KEEP))}; choose from {','.join(KEEP)}")
    text = read_text(a.input, a.encoding_errors)
    run(Pipeline(parser=a.parser, seg=a.seg, batch_size=a.batch_size), text, a.input_format, keep, a.comment_lines,
        a.output, a.gold, error=ap.error)


def run(p, text, fmt, keep, comment_lines, output, gold=None, verbose=True, error=sys.exit):
    """Parse `text` in input format `fmt` with Pipeline p, write CoNLL-U to output ('-' = stdout); verbose: counts and
    timing (excluding model loading) to stderr; gold: also score against this CoNLL-U (needs an output file)."""
    if gold and output == "-":
        error("--gold needs --output FILE")
    t0 = time.time()  # load the models first, so that the parse time below is parsing only
    p.parser()
    if fmt in ("text", "sentences"):
        p.segmenter()
    t1 = time.time()
    if fmt == "text":
        out = p.parse_text(text, comment_lines=comment_lines)
    elif fmt == "conllu":
        out = p.parse_conllu(text, keep=keep)
    else:
        out = p.parse_lines(text, fmt)
    if p.device.type == "cuda":  # GPU work is asynchronous: wait for it before taking the time
        torch.cuda.synchronize()
    t2 = time.time()
    if output == "-":
        write_conllu(out, sys.stdout)
    else:
        write_conllu(out, output)
    n_tok = sum(len(s.tokens) for s in out)
    if verbose:
        print(f"chars={len(text)} sents={len(out)} tokens={n_tok}", file=sys.stderr)
        print(f"TIME load={t1 - t0:.1f}s | parse={t2 - t1:.1f}s ({n_tok / max(t2 - t1, 1e-9):.0f} tok/s, "
              f"{len(text) / max(t2 - t1, 1e-9):.0f} chars/s)", file=sys.stderr)
    if gold:
        r = ude.evaluate(ude.load_conllu_file(gold), ude.load_conllu_file(output))
        m = {k: 100 * r[k].f1 for k in ["Sentences"] + METRICS}
        # sel = mean of LAS, MLAS and BLEX: the single number used for checkpoint selection in training
        print("RAW " + " ".join(f"{k}={m[k]:.2f}" for k in ["Sentences"] + METRICS)
              + f" sel={(m['LAS'] + m['MLAS'] + m['BLEX']) / 3:.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
