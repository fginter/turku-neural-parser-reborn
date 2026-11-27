"""Command line: input (raw text, sentences, tokenized or CoNLL-U) -> CoNLL-U.

python -m udmono.pipeline --parser DIR [--seg DIR] [--input-format text|sentences|tokenized|conllu] [--input F] [--output F]
  --comment-lines   in text format, lines starting with '# ' are metadata, not text (always on in the line formats)
  --keep LIST       conllu input: columns copied verbatim from the input, '_' included
                    (words,upos,xpos,feats,lemma,tree,deps,misc; default misc). Empty nodes (enhanced UD) are kept
                    with deps and a matching word split (words,deps), else dropped with a warning
  --encoding-errors strict (default: stop on invalid UTF-8) | replace (U+FFFD, for large unattended runs)
  --gold F          score the output against this CoNLL-U with the official script
  --chunk-chars N   the input is parsed and written piece by piece, pieces of about N characters (default 200000)
Input/output default to stdin/stdout; progress (a bar, if stderr is a terminal), timing and scores go to stderr.

This is the development and build-time entry point: it runs training run directories (not packs) and is what the
release build used for the raw-text evaluation (roihu/release218.sbatch, its "TIME" and "RAW" lines are the
published speed and scores). Users run packs through `udmono parse` (cli.py), which shares run() below.
"""
import argparse
import gzip
import os
import sys
import time

import torch

from .precision import autocast
from . import conll18_ud_eval as ude
from .api import Pipeline
from .conllu import write_conllu
from .formats import CHUNK_CHARS, FORMATS, KEEP
from .train import METRICS


def read_text(path, errors="strict"):
    """Read UTF-8 input ('-' = stdin; a path ending in .gz is gunzipped). strict: exit with the byte offset of the
    first invalid sequence; replace: U+FFFD per bad byte, with a warning giving the count."""
    if path == "-":
        data = sys.stdin.buffer.read()
    else:
        with (gzip.open if path.endswith(".gz") else open)(path, "rb") as f:
            data = f.read()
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
    ap.add_argument("--chunk-chars", type=int, default=CHUNK_CHARS)
    ap.add_argument("--gold")
    a = ap.parse_args(argv)
    keep = [k for k in a.keep.split(",") if k]
    if a.input_format in ("text", "sentences") and not a.seg:
        ap.error(f"--input-format {a.input_format} needs --seg")
    if set(keep) - set(KEEP):
        ap.error(f"--keep: unknown {sorted(set(keep) - set(KEEP))}; choose from {','.join(KEEP)}")
    text = read_text(a.input, a.encoding_errors)
    run(Pipeline(parser=a.parser, seg=a.seg, batch_size=a.batch_size), text, a.input_format, keep, a.comment_lines,
        a.output, a.gold, error=ap.error, chunk_chars=a.chunk_chars)


def output_path(path, outdir=None):
    """Batch mode output name: dir/book.txt -> dir/book_parsed.conllu (in outdir if given); book.txt.gz ->
    book_parsed.conllu.gz."""
    gz = path.endswith(".gz")
    stem = os.path.splitext(os.path.basename(path[:-3] if gz else path))[0]
    return os.path.join(outdir or os.path.dirname(path), stem + "_parsed.conllu" + (".gz" if gz else ""))


def _open_out(output, gz=None):
    """Output file ('-' = stdout); gzipped if gz, default: if the path ends in .gz."""
    if output == "-":
        return sys.stdout
    if output.endswith(".gz") if gz is None else gz:
        return gzip.open(output, "wt", encoding="utf-8")
    return open(output, "w", encoding="utf-8")


def run(p, text, fmt, keep, comment_lines, output, gold=None, verbose=True, error=sys.exit, chunk_chars=CHUNK_CHARS,
        desc="udmono", part=False):
    """Parse `text` in input format `fmt` with Pipeline p, write CoNLL-U to output ('-' = stdout); verbose: counts and
    timing (excluding model loading) to stderr; gold: also score against this CoNLL-U (needs an output file).
    Streams: the input is parsed in pieces of about chunk_chars characters (Pipeline.stream), each written as soon as
    it is parsed, so memory does not grow with the input; a progress bar (labelled desc) goes to stderr if it is a
    terminal. An output path ending in .gz is gzipped. part: write to output + ".part" and rename it when complete
    (batch mode: an interrupted run leaves no complete-looking file)."""
    from tqdm import tqdm
    if gold and output == "-":
        error("--gold needs --output FILE")
    if chunk_chars < 1:
        error("--chunk-chars must be positive")
    t0 = time.time()  # load the models first, so that the parse time below is parsing only
    p.parser()
    if fmt in ("text", "sentences"):
        p.segmenter()
    t1 = time.time()
    target = output + ".part" if part and output != "-" else output
    f = _open_out(target, gz=output.endswith(".gz"))  # by the final name: X.gz.part is gzipped too
    n_sent = n_tok = 0
    # disable=None: the bar is shown only when stderr is a terminal (not in logs or pipes)
    with tqdm(total=len(text), unit="char", unit_scale=True, disable=None, file=sys.stderr, desc=desc,
              dynamic_ncols=True) as bar:
        for n_chars, doc in p._pieces(text, fmt, comment_lines, keep, chunk_chars=chunk_chars):
            write_conllu(doc, f)
            f.flush()  # a long run shows its output as it goes, and keeps what was done if it is stopped
            n_sent += len(doc)
            n_tok += sum(len(s.tokens) for s in doc)
            bar.update(n_chars)
            bar.set_postfix(sents=n_sent, refresh=False)
    if f is not sys.stdout:
        f.close()
        if target != output:
            os.replace(target, output)
    if p.device.type == "cuda":  # GPU work is asynchronous: wait for it before taking the time
        torch.cuda.synchronize()
    t2 = time.time()
    if verbose:
        print(f"chars={len(text)} sents={n_sent} tokens={n_tok}", file=sys.stderr)
        print(f"TIME load={t1 - t0:.1f}s | parse={t2 - t1:.1f}s ({n_tok / max(t2 - t1, 1e-9):.0f} tok/s, "
              f"{len(text) / max(t2 - t1, 1e-9):.0f} chars/s)", file=sys.stderr)
    if gold:
        r = ude.evaluate(*(ude.load_conllu((gzip.open if f.endswith('.gz') else open)(f, 'rt', encoding='utf-8'))
                           for f in (gold, output)))
        m = {k: 100 * r[k].f1 for k in ["Sentences"] + METRICS}
        # sel = mean of LAS, MLAS and BLEX: the single number used for checkpoint selection in training
        print("RAW " + " ".join(f"{k}={m[k]:.2f}" for k in ["Sentences"] + METRICS)
              + f" sel={(m['LAS'] + m['MLAS'] + m['BLEX']) / 3:.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
