"""udmono command line: raw text -> CoNLL-U for Universal Dependencies treebanks.

  udmono parse -t fi_tdt [input.txt] [-o output.conllu]      raw text -> CoNLL-U (stdin/stdout by default)
  udmono parse -t fi_tdt -f conllu --keep misc,words < in.conllu
  udmono parse -t fi_tdt a.txt b.txt.gz --outdir out         several files, models loaded once:
                                                             out/a_parsed.conllu, out/b_parsed.conllu.gz (no --outdir:
                                                             next to each input)
  udmono list                                                treebanks available in the model source
  udmono download fi_tdt en_ewt                              fetch packs ahead of time (e.g. before going offline)
  udmono demo [--preload fi_tdt en_ewt] [--share]            web demo (pip install 'udmono[demo]')

-t takes a UD treebank code (see udmono list). Models come from --models: a local pack root, a Hugging Face Hub
repo or an https:// URL of a copy of a root; several separated by commas are tried in order (default
$UDMONO_MODELS, else the published models on the Hugging Face Hub). Input formats:
  text       raw text; sentence and token boundaries are predicted (default)
  sentences  one sentence per line; tokens are predicted
  tokenized  one sentence per line, tokens separated by spaces
  conllu     CoNLL-U; tokens (and the --keep columns) are taken from the input
In the line formats, lines starting with '# ' are metadata for the next sentence and blank lines start paragraphs.
Input of any size is parsed and written piece by piece (about 200k characters each, cut at blank lines where
possible): memory stays flat and output appears as it goes; a progress bar goes to stderr if it is a terminal.
"""
import argparse
import os
import sys

from .formats import CHUNK_CHARS, FORMATS, KEEP

# Python 3.14's argparse colours help text by default; the colours (yellow on white) are unreadable on light
# terminals, so they are off. Older Pythons do not colour and do not know the argument.
NO_COLOR = {"color": False} if sys.version_info >= (3, 14) else {}


def _parse(a, ap):
    """udmono parse: packs (-t CODE) or, for development, run directories (--parser/--seg)."""
    from .api import Pipeline
    from .pipeline import output_path, read_text, run
    keep = [k for k in a.keep.split(",") if k]
    if set(keep) - set(KEEP):
        ap.error(f"--keep: unknown {sorted(set(keep) - set(KEEP))}; choose from {','.join(KEEP)}")
    if a.parser:  # development: training run directories
        if a.input_format in ("text", "sentences") and not a.seg:
            ap.error(f"--input-format {a.input_format} needs --seg")
        p = Pipeline(parser=a.parser, seg=a.seg, device=a.device, batch_size=a.batch_size)
    elif a.treebank:
        p = Pipeline(models=a.models, device=a.device, batch_size=a.batch_size)
        try:
            p.load(a.treebank)
        except KeyError as e:
            ap.error(e.args[0])
    else:
        ap.error("-t/--treebank is required")
    inputs = a.input or ["-"]
    batch = len(inputs) > 1 or a.outdir is not None
    if batch:
        if a.output != "-":
            ap.error("-o/--output takes one input; with several inputs (or --outdir) each FILE is written to "
                     "FILE_parsed.conllu (next to it, or in --outdir)")
        if a.gold:
            ap.error("--gold takes one input")
        if "-" in inputs:
            ap.error("stdin ('-') cannot be one of several inputs; give file names")
        outs = [output_path(f, a.outdir) for f in inputs]
        if len(set(outs)) < len(outs):
            dup = sorted({o for o in outs if outs.count(o) > 1})
            ap.error(f"several inputs would be written to the same file: {', '.join(dup)}")
        missing = [f for f in inputs if not os.path.isfile(f)]
        if missing:  # check all names before loading models and parsing for hours
            ap.error(f"no such file: {', '.join(missing)}")
        if a.outdir:
            os.makedirs(a.outdir, exist_ok=True)
    else:
        outs = [a.output]
    for k, (f, out) in enumerate(zip(inputs, outs)):
        if batch:
            print(f"udmono: [{k + 1}/{len(inputs)}] {f} -> {out}", file=sys.stderr)
        run(p, read_text(f, a.encoding_errors), a.input_format, keep, a.comment_lines, out, a.gold,
            verbose=a.verbose or bool(a.gold), error=ap.error, chunk_chars=a.chunk_chars,
            desc=os.path.basename(f) if batch else "udmono", part=batch)


def _list(a, ap):
    """udmono list: the source's catalog as a tab-separated table."""
    from .packs import open_source
    cat = open_source(a.models or _default_models())[1]
    print("code\tlanguage\tUD\ttreebank_license\ttrain_sentences")
    for code, t in sorted(cat["treebanks"].items()):
        print(f"{code}\t{t['language_name']}\t{t['ud_version']}\t{t['license']}\t{t['train_sentences']}")


def _download(a, ap):
    """udmono download: packs and the base encoder they need, so that parsing afterwards works offline. Prints one
    "<name>\t<local path>" line per download."""
    import json
    import os
    from .packs import ENCODER_DIR, fetch, open_source, resolve
    src, cat = open_source(a.models or _default_models())
    try:
        codes = [resolve(cat, n) for n in a.names]
    except KeyError as e:
        ap.error(e.args[0])
    encoders = set()
    for code in codes:
        path = fetch(src, code, cat)
        with open(os.path.join(path, "parser_config.json"), encoding="utf-8") as f:
            encoders.add(json.load(f)["encoder"])
        print(f"{code}\t{path}")
    if os.path.isdir(os.path.join(src, ENCODER_DIR)) or ENCODER_DIR in cat.get("files", {}):
        print(f"encoder\t{fetch(src, ENCODER_DIR, cat)}")
    else:
        from huggingface_hub import snapshot_download
        for name in sorted(encoders):  # the files transformers loads (no TF/Flax/ONNX copies)
            print(f"encoder\t{snapshot_download(name, allow_patterns=['*.json', '*.safetensors', '*.model'])}")


def _demo(a, ap):
    """udmono demo: a clear message instead of an ImportError when gradio is missing."""
    import importlib.util
    if importlib.util.find_spec("gradio") is None:
        ap.exit(1, "udmono: error: the demo needs gradio: pip install 'udmono[demo]'\n")
    from .demo import run
    run(a)


def _default_models():
    """packs.DEFAULT_MODELS, imported only when needed."""
    from .packs import DEFAULT_MODELS
    return DEFAULT_MODELS


def main(argv=None):
    """The `udmono` command: subcommands parse, list, download, demo (see the module docstring)."""
    ap = argparse.ArgumentParser(prog="udmono", description=__doc__.split("\n")[0], **NO_COLOR,
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    common = argparse.ArgumentParser(add_help=False, **NO_COLOR)
    common.add_argument("--models", help="pack root: directory, Hub repo id or URL; comma-separated = fallbacks "
                        "(default: $UDMONO_MODELS, else the published models)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("parse", parents=[common], help="parse text into CoNLL-U", **NO_COLOR)
    p.add_argument("input", nargs="*", help="input file(s) (default: stdin); .gz is read gunzipped. Several files "
                   "(or --outdir): each FILE is written to FILE_parsed.conllu(.gz), the models are loaded once")
    p.add_argument("-t", "--treebank", help="UD treebank code, e.g. fi_tdt (see: udmono list)")
    p.add_argument("-o", "--output", default="-", help="output file for one input (default: stdout; .gz: gzipped)")
    p.add_argument("--outdir", help="write FILE_parsed.conllu(.gz) for each input here (default: next to the input)")
    p.add_argument("-f", "--input-format", choices=FORMATS, default="text")
    p.add_argument("--keep", default="misc", help=f"conllu input: columns copied from the input ({','.join(KEEP)}); empty nodes are kept with words,deps")
    p.add_argument("--comment-lines", action="store_true",
                   help="text format: lines starting with '# ' are metadata, not text")
    p.add_argument("--encoding-errors", choices=("strict", "replace"), default="strict",
                   help="invalid UTF-8 input: stop (strict) or replace with U+FFFD")
    p.add_argument("--device", help="cpu, cuda, cuda:1, ... (default: cuda if available)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--chunk-chars", type=int, default=CHUNK_CHARS,
                   help="the input is parsed and written in pieces of about this many characters, cut at blank "
                   "lines where possible; memory grows with it, not with the input (default %(default)s)")
    p.add_argument("-v", "--verbose", action="store_true", help="counts and timing to stderr")
    p.add_argument("--gold", help="score the output against this CoNLL-U (official script; needs -o)")
    p.add_argument("--parser", help=argparse.SUPPRESS)  # development: training run directories instead of packs
    p.add_argument("--seg", help=argparse.SUPPRESS)
    p.set_defaults(func=_parse)

    s = sub.add_parser("list", parents=[common], help="list the available treebanks", **NO_COLOR)
    s.set_defaults(func=_list)

    d = sub.add_parser("download", parents=[common], help="download packs (treebank codes)", **NO_COLOR)
    d.add_argument("names", nargs="+")
    d.set_defaults(func=_download)

    w = sub.add_parser("demo", help="web demo (needs: pip install 'udmono[demo]')", **NO_COLOR)
    from .demo import add_args
    add_args(w)
    w.set_defaults(func=_demo)

    a = ap.parse_args(argv)
    try:
        a.func(a, ap)
    except OSError as e:  # missing input file, model root, unwritable output: a message, not a traceback
        ap.exit(1, f"udmono: error: {e}\n")


if __name__ == "__main__":
    sys.exit(main())
