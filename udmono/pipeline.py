"""Raw text -> CoNLL-U: segmenter (tokens, sentences) then the parser model (MWT expansion, tags, lemmas, trees).
python -m udmono.pipeline --seg DIR --parser DIR --input text.txt --output out.conllu [--gold gold.conllu]"""
import argparse
import sys
import time

import torch

from . import conll18_ud_eval as ude
from . import seg_train
from .conllu import write_conllu
from .train import METRICS, load_model


def read_text(path, errors="strict"):
    """Read UTF-8 input. strict: exit with the byte offset of the first invalid sequence; replace: U+FFFD per bad
    byte, with a warning giving the count."""
    data = open(path, "rb").read()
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
    model.eval()
    dev = model.device
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        return model.predict_sentences(sents, aligner, batch_size)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True, help="segmenter run dir (seg.pt)")
    ap.add_argument("--parser", required=True, help="parser run dir (model.pt)")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--gold", help="score the output against this CoNLL-U")
    ap.add_argument("--encoding-errors", choices=("strict", "replace"), default="strict",
                    help="invalid UTF-8 in the input: strict = stop with an error (default); replace = substitute "
                         "U+FFFD for each bad byte and carry on, for large unattended runs")
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text = read_text(a.input, a.encoding_errors)
    def now():
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return time.time()
    t0 = now()
    seg, seg_al = seg_train.load_model(a.seg, dev)
    t1 = now()
    sents = seg_train.segment_text(seg, seg_al, text)
    t2 = now()
    del seg
    parser, par_al = load_model(a.parser, dev)
    t3 = now()
    pred = parse_sentences(parser, par_al, sents)
    t4 = now()
    write_conllu(pred, a.output)
    n_tok = sum(len(s.tokens) for s in pred)
    run = (t2 - t1) + (t4 - t3)
    print(f"chars={len(text)} sents={len(pred)} tokens={n_tok}")
    print(f"TIME load seg={t1 - t0:.1f}s parser={t3 - t2:.1f}s | segment={t2 - t1:.1f}s "
          f"({n_tok / (t2 - t1):.0f} tok/s) parse={t4 - t3:.1f}s ({n_tok / (t4 - t3):.0f} tok/s) | "
          f"total excl. loading={run:.1f}s ({n_tok / run:.0f} tok/s, {len(text) / run:.0f} chars/s)")
    if a.gold:
        r = ude.evaluate(ude.load_conllu_file(a.gold), ude.load_conllu_file(a.output))
        m = {k: 100 * r[k].f1 for k in ["Sentences"] + METRICS}
        print("RAW " + " ".join(f"{k}={m[k]:.2f}" for k in ["Sentences"] + METRICS)
              + f" sel={(m['LAS'] + m['MLAS'] + m['BLEX']) / 3:.2f}")


if __name__ == "__main__":
    main()
