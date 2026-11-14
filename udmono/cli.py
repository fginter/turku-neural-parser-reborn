"""Command line.

  udmono parse -l fi [input.txt] [-o output.conllu]      raw text -> CoNLL-U (stdin/stdout by default)
  udmono parse -l fi -f conllu --keep misc,words < in.conllu
  udmono list                                            treebanks available in the model source
  udmono download fi en_ewt                              fetch packs ahead of time (e.g. before going offline)

-l takes a language code (its default treebank) or a treebank code. Models come from --models (a local pack root
or a Hugging Face Hub repo; default $UDMONO_MODELS). Input formats:
  text       raw text; sentence and token boundaries are predicted (default)
  sentences  one sentence per line; tokens are predicted
  tokenized  one sentence per line, tokens separated by spaces
  conllu     CoNLL-U; tokens (and the --keep columns) are taken from the input
In the line formats, lines starting with '# ' are metadata for the next sentence and blank lines start paragraphs.
"""
import argparse
import sys

from .formats import FORMATS, KEEP


def _parse(a, ap):
    from .api import Pipeline
    from .pipeline import read_text, run
    keep = [k for k in a.keep.split(",") if k]
    if set(keep) - set(KEEP):
        ap.error(f"--keep: unknown {sorted(set(keep) - set(KEEP))}; choose from {','.join(KEEP)}")
    if a.parser:  # development: training run directories
        p = Pipeline(parser=a.parser, seg=a.seg, device=a.device, batch_size=a.batch_size)
    elif a.lang:
        p = Pipeline(models=a.models, device=a.device, batch_size=a.batch_size)
        try:
            p.load(a.lang)
        except KeyError as e:
            ap.error(e.args[0])
    else:
        ap.error("-l/--lang is required")
    text = read_text(a.input, a.encoding_errors)
    run(p, text, a.input_format, keep, a.comment_lines, a.output, a.gold, verbose=a.verbose or bool(a.gold),
        error=ap.error)


def _list(a, ap):
    from .packs import read_catalog
    cat = read_catalog(a.models or _default_models())
    defaults = set(cat["defaults"].values())
    print("code\tlanguage\tUD\tlicense\ttrain_sentences\tdefault")
    for code, t in sorted(cat["treebanks"].items()):
        print(f"{code}\t{t['language_name']}\t{t['ud_version']}\t{t['license']}\t{t['train_sentences']}\t"
              + ("yes" if code in defaults else ""))


def _download(a, ap):
    from .packs import fetch, read_catalog
    src = a.models or _default_models()
    cat = read_catalog(src)
    for name in a.names:
        code = name if name in cat["treebanks"] else cat["defaults"].get(name)
        if code is None:
            ap.error(f"unknown language or treebank {name!r}")
        print(f"{code}\t{fetch(src, code)}")


def _default_models():
    from .packs import DEFAULT_MODELS
    return DEFAULT_MODELS


def main(argv=None):
    ap = argparse.ArgumentParser(prog="udmono", description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--models", help="pack root directory or Hub repo id (default: $UDMONO_MODELS)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("parse", parents=[common], help="parse text into CoNLL-U")
    p.add_argument("input", nargs="?", default="-", help="input file (default: stdin)")
    p.add_argument("-l", "--lang", help="language code (default treebank) or treebank code, e.g. fi or fi_tdt")
    p.add_argument("-o", "--output", default="-", help="output file (default: stdout)")
    p.add_argument("-f", "--input-format", choices=FORMATS, default="text")
    p.add_argument("--keep", default="misc", help=f"conllu input: columns copied from the input ({','.join(KEEP)})")
    p.add_argument("--comment-lines", action="store_true",
                   help="text format: lines starting with '# ' are metadata, not text")
    p.add_argument("--encoding-errors", choices=("strict", "replace"), default="strict",
                   help="invalid UTF-8 input: stop (strict) or replace with U+FFFD")
    p.add_argument("--device", help="cpu, cuda, cuda:1, ... (default: cuda if available)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("-v", "--verbose", action="store_true", help="counts and timing to stderr")
    p.add_argument("--gold", help="score the output against this CoNLL-U (official script; needs -o)")
    p.add_argument("--parser", help=argparse.SUPPRESS)  # development: training run directories instead of packs
    p.add_argument("--seg", help=argparse.SUPPRESS)
    p.set_defaults(func=_parse)

    s = sub.add_parser("list", parents=[common], help="list the available treebanks")
    s.set_defaults(func=_list)

    d = sub.add_parser("download", parents=[common], help="download packs (language or treebank codes)")
    d.add_argument("names", nargs="+")
    d.set_defaults(func=_download)

    a = ap.parse_args(argv)
    a.func(a, ap)


if __name__ == "__main__":
    sys.exit(main())
