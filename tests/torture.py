"""Torture test of the raw-text pipeline: adversarial inputs through segmenter + parser, checking invariants.
python tests/torture.py --seg RUN_DIR --parser RUN_DIR [--seg ... --parser ...] [--out DIR] [--only NAME...]

Per case it reports PASS / FAIL (invariant broken) / CRASH (exception) / SLOW (over --budget seconds), with the
reason. Invariants:
  - output loads in the official conll18 evaluator (ids, heads in range, single root, no cycles, no empty forms)
  - the non-whitespace characters of the token forms, in order, equal those of the input (byte-faithful text)
  - no tab/newline inside any field; non-empty LEMMA, UPOS, DEPREL; `# text` has no newline
  - `# text` equals the sentence's token span from the input with whitespace collapsed
"""
import argparse
import faulthandler
import io
import logging
import resource
import os
import signal
import sys
import time
import traceback

sys.path.insert(0, os.getcwd())
import torch

from udmono import conll18_ud_eval as ude
from udmono import seg_train
from udmono import model as udmodel
from udmono import segment as udseg
from udmono.conllu import Sentence, Token, Word, write_conllu
from udmono.pipeline import parse_sentences
from udmono.train import load_model

UPOS = set("ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split())


def nows(s):
    return "".join(s.split())


def preview(x):
    if isinstance(x, Sentence):
        return f"<Sentence of {len(x.tokens)} tokens>"
    if isinstance(x, tuple):
        return f"<file {x[1]}>"
    return repr(x[:60]) + (f"... ({len(x)} chars)" if len(x) > 60 else "")


def unk_chars(tok, n=12):
    """Characters the encoder's tokenizer maps to <unk> only (candidates from rarely covered blocks)."""
    cands = ["\U0002A700", "\U0002B740", "\U0002CEB0", "\U00030000", "", "", "\U000F0000", "͸",
             "\U00013000", "\U00010000", "\U0001D11E", "⺀", "ꙮ", "\U0001E900", "\U00011000", "ᲀ",
             "\U00016A40", "\U0001F9FF", "\U0001FAE0", "⯿", "�", "\U0001F600", "ᴀ", "ༀ"]
    out = []
    for c in cands:
        ids = tok(c, add_special_tokens=False)["input_ids"]
        ids = [i for i in ids if i != tok.convert_tokens_to_ids("▁")]
        if ids and all(i == tok.unk_token_id for i in ids):
            out.append(c)
    return out[:n]


def cases(unk):
    U = unk or [""]
    u = lambda k: "".join(U[i % len(U)] for i in range(k))
    words = "talo koira juoksee nopeasti metsään ja kissa istuu ikkunalla".split()
    c = {}
    # trivial / degenerate
    c["empty"] = ""
    c["spaces_only"] = "   \n\n \t  "
    c["one_char"] = "a"
    c["one_punct"] = "."
    c["only_punct_run"] = "!?" * 2500
    c["ellipsis_run"] = "." * 5000
    # long sentences
    c["5000_words_no_punct"] = " ".join(words[i % len(words)] for i in range(5000))
    c["2000_words_commas"] = ", ".join(words[i % len(words)] for i in range(2000)) + "."
    c["10000_tiny_sents"] = " ".join("Ok." for _ in range(10000))
    # long tokens
    c["token_50k_letters"] = "Tämä on " + "a" * 50000 + " sana."
    c["token_300_compound"] = "Se oli " + "kaupunginvaltuusto" * 17 + "kokous."
    c["base64_blob"] = "Data: " + ("QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0NTY3ODkrLw==" * 220) + " loppu."
    c["url_long"] = "Katso https://example.com/" + "/".join("polku%d" % i for i in range(800)) + "?q=1 nyt."
    # emoji
    c["emoji_token_1000"] = "Hän sanoi " + "😀" * 1000 + " ja lähti."
    c["emoji_token_5000_zwj"] = "Perhe " + "👩‍👩‍👧‍👦" * 5000 + " tuli."
    c["emoji_flags_skin"] = " ".join(["🇫🇮🇺🇳👍🏽👍🏿"] * 300) + "."
    c["emoji_glued_words"] = "😀".join(words * 50) + "."
    c["emoji_only_text"] = "🔥" * 20000
    # <unk>
    c["unk_single_token"] = u(1)
    c["unk_sentence_tokens"] = " ".join(u(1 + i % 3) for i in range(60)) + "."
    c["unk_sentences_many"] = " ".join(" ".join(u(2) for _ in range(12)) + "." for _ in range(50))
    c["unk_token_huge"] = "Sana " + u(3000) + " loppu."
    c["unk_mixed"] = " ".join(f"{w} {u(2)}" for w in words * 20) + "."
    c["unk_only_document"] = u(20000)
    # invisible / whitespace-like / control characters
    c["zero_width_tokens"] = " ".join(["​", "‍‍", "﻿", "­", "⁠"] * 40) + " end."
    c["zero_width_only"] = "​" * 5000
    c["bom_start"] = "﻿Tämä on lause. Toinen lause."
    c["odd_whitespace"] = "Yksi kaksi　kolme neljä viisi\x0bkuusi\x0cseitsemän\u0085kahdeksan."
    c["crlf_lines"] = "Rivi yksi.\r\nRivi kaksi.\r\n\r\nKappale kaksi.\r\n"
    c["control_chars"] = "Ohjaus\x00merkit\x01ja\x1bescape\x7fja‏‮RTL lopuksi."
    c["tabs_conllu_injection"] = "1\tfoo\t_\t_\n# sent_id = evil\n2\tbar\t_\n\nloppu."
    c["hash_lines"] = "# tämä ei ole kommentti\n## eikä tämä\n#\n# text = väärä"
    # combining marks / scripts
    c["combining_zalgo"] = " ".join("z" + "̷̖́" * 30 for _ in range(100)) + "."
    c["combining_only"] = "́" * 3000
    c["mixed_scripts"] = "Hän sanoi: 你好世界，こんにちは! مرحبا بالعالم. Привет, мир! שלום עולם. नमस्ते दुनिया।"
    c["cjk_no_spaces_long"] = "我们今天去公园散步然后吃饭" * 800
    c["rtl_arabic_long"] = " ".join(["هذا نص عربي طويل جدا"] * 1000) + "."
    c["numbers_spaces"] = "Hinta oli 1 000 000 euroa ja 3,14 % sekä 12.11.2026 klo 18.00."
    c["html_code"] = "<div class=\"x\">if (a<b) { return a&&b; }</div>\nfor i in range(10): print(i)"
    c["repeated_newlines"] = "Lause.\n\n\n\n\n\n\n\n\n\nToinen." + "\n" * 5000 + "Kolmas."
    c["very_long_line_no_ws"] = ("abc,def;ghi:jkl!" * 4000)
    # huge inputs: the segmenter labels slices of 200k chars; the parser caps sentence and token sizes
    c["doc_1M_chars"] = ("Tämä on tavallinen lause, jossa on muutama sana. Toinen lause tulee perään! " * 13500)
    c["token_1M_chars"] = "a" * 1_000_000
    c["sents_300_tokens_of_10k"] = " ".join("b" * 10_000 for _ in range(300)) + "."
    return c


def check(text, sents, need_text=True):
    """Invariant violations (list of strings) for pipeline output `sents` on input `text`."""
    errs = []
    f = io.StringIO()
    write_conllu(sents, f)
    f.seek(0)
    try:
        ude.load_conllu(f)
    except Exception as e:  # noqa: BLE001
        if sents or nows(text):
            errs.append(f"conll18 load: {e}")
    forms = "".join(nows(t.form) for s in sents for t in s.tokens)
    if forms != nows(text):
        a, b = forms, nows(text)
        k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
        errs.append(f"text not preserved at char {k}: out {a[k:k + 20]!r} vs in {b[k:k + 20]!r} "
                    f"(len {len(a)} vs {len(b)})")
    for si, s in enumerate(sents):
        for c in s.comments:
            if "\n" in c or "\r" in c:
                errs.append(f"sent {si}: newline in comment")
        tx = [c[len("# text = "):] for c in s.comments if c.startswith("# text = ")]
        if not tx:
            if need_text:
                errs.append(f"sent {si}: no # text")
        elif nows(tx[0]) != "".join(nows(t.form) for t in s.tokens):
            errs.append(f"sent {si}: # text != tokens")
        if not s.tokens:
            errs.append(f"sent {si}: empty sentence")
        for t in s.tokens:
            if not t.form or any(ch in t.form for ch in "\t\n\r"):
                errs.append(f"sent {si}: bad token form {t.form[:20]!r}")
            for w in t.words:
                for ci, col in enumerate(w.cols):
                    if not col or any(ch in col for ch in "\t\n\r"):
                        errs.append(f"sent {si}: bad column {ci} {col[:20]!r}")
                if w.upos not in UPOS:
                    errs.append(f"sent {si}: UPOS {w.upos!r}")
        if len(errs) > 20:
            break
    return errs[:20]


class Timeout(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", action="append", required=True)
    ap.add_argument("--parser", action="append", required=True)
    ap.add_argument("--out", default="torture_out")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--budget", type=float, default=120.0, help="seconds per case before SLOW (case is aborted at 5x)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)

    logging.basicConfig(level=logging.WARNING, format="  [%(levelname)s %(name)s] %(message)s", stream=sys.stdout)
    faulthandler.enable()

    def on_alarm(*_):
        raise Timeout()
    signal.signal(signal.SIGALRM, on_alarm)
    summary = []
    for seg_dir, par_dir in zip(a.seg, a.parser):
        name = os.path.basename(par_dir.rstrip("/"))
        seg, seg_al = seg_train.load_model(seg_dir, dev)
        parser, par_al = load_model(par_dir, dev)
        unk = unk_chars(seg_al.tok)
        print(f"\n##### models: {seg_dir} + {par_dir}\n<unk>-only chars found: {[hex(ord(c)) for c in unk]}", flush=True)
        cs = cases(unk)
        # parser alone on huge gold-tokenized sentences (bypasses the segmenter's 300-token guard): must be cut into
        # chunks internally and come back as one valid sentence with every token
        for n in (10_000, 100_000):
            toks = [Token(w, "_", [Word([str(i + 1), w] + ["_"] * 8)]) for i, w in
                    enumerate(("sana", "ja", "toinen", ",", "kolmas") * (n // 5))]
            cs[f"parser_only_{n}_tokens"] = Sentence([], toks)
        bad = os.path.join(a.out, "invalid_utf8.txt")  # the CLI reads files: invalid UTF-8 / mixed encodings
        with open(bad, "wb") as fb:
            fb.write("Tämä on lause. ".encode("utf-8") + b"\xff\xfe\xc3(\x80 " + "Toinen.".encode("latin-1"))
        cs["cli_invalid_utf8_strict"] = ("CLI", bad, "strict")    # must stop with a clear message, not a traceback
        cs["cli_invalid_utf8_replace"] = ("CLI", bad, "replace")  # must parse, bad bytes -> U+FFFD
        for cname, text in cs.items():
            if a.only and cname not in a.only:
                continue
            status, why, t0 = "PASS", "", time.time()
            stage, t_seg, t_par, out = "segment", 0.0, 0.0, []
            for k in udmodel.GUARD_COUNTS:
                udmodel.GUARD_COUNTS[k] = 0
            udseg.FORCED_BREAKS[0] = 0
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            print(f"--- {name} {cname}: {preview(text)}", flush=True)
            faulthandler.dump_traceback_later(a.budget * 4, exit=False)  # stack dump if it hangs
            signal.alarm(int(a.budget * 5))
            try:
                if isinstance(text, tuple):  # whole CLI on a file
                    from udmono import pipeline
                    outp = os.path.join(a.out, f"{name}.{cname}.conllu")
                    errs = []
                    try:
                        pipeline.main(["--seg", seg_dir, "--parser", par_dir, "--input", text[1], "--output", outp,
                                       "--encoding-errors", text[2]])
                        if text[2] == "strict":
                            errs.append("strict mode did not stop on invalid UTF-8")
                        else:
                            got = open(outp, encoding="utf-8").read()
                            if "\ufffd" not in got:
                                errs.append("no U+FFFD in output")
                    except SystemExit as e:
                        if text[2] != "strict" or "invalid UTF-8 at byte" not in str(e.code):
                            errs.append(f"unexpected exit: {e.code}")
                        else:
                            print(f"  strict exit message: {e.code}")
                elif isinstance(text, Sentence):
                    stage = "parse"
                    tp = time.time()
                    out = parse_sentences(parser, par_al, [text])
                    t_par = time.time() - tp
                    errs = check("".join(t.form for t in text.tokens), out, need_text=False)
                    if len(out) != 1 or len(out[0].tokens) != len(text.tokens):
                        errs.append(f"expected 1 sentence with {len(text.tokens)} tokens, got {len(out)} sentences")
                else:
                    ts = time.time()
                    sents = seg_train.segment_text(seg, seg_al, text)
                    t_seg = time.time() - ts
                    stage = "parse"
                    tp = time.time()
                    out = parse_sentences(parser, par_al, sents)
                    t_par = time.time() - tp
                    errs = check(text, out)
                    with open(os.path.join(a.out, f"{name}.{cname}.conllu"), "w", encoding="utf-8") as fo:
                        write_conllu(out, fo)
                if errs:
                    status, why = "FAIL", " | ".join(errs[:3])
            except Timeout:
                status, why = "CRASH", f"aborted after {a.budget * 5:.0f}s in {stage}"
            except Exception as e:  # noqa: BLE001
                status, why = "CRASH", f"in {stage}: {type(e).__name__}: {e}"[:300]
                traceback.print_exc()
            finally:
                signal.alarm(0)
                faulthandler.cancel_dump_traceback_later()
            dt = time.time() - t0
            if status == "PASS" and dt > a.budget:
                status, why = "SLOW", ""
            n_in = len(text.tokens) if isinstance(text, Sentence) else 0 if isinstance(text, tuple) else len(text)
            gpu = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
            n_tok = sum(len(x.tokens) for x in out if x)
            n_w = sum(len(x.words) for x in out if x)
            mx = max((len(x.tokens) for x in out if x), default=0)
            g = udmodel.GUARD_COUNTS
            line = (f"{status:5s} {name:22s} {cname:26s} in={n_in:8d} {dt:6.1f}s (seg {t_seg:5.1f} parse {t_par:5.1f}) "
                    f"sents={len(out)} toks={n_tok} words={n_w} maxtoks={mx} gpu={gpu:.1f}G rss_max={rss:.1f}G "
                    f"guards: forced_breaks={udseg.FORCED_BREAKS[0]} chunked={g['sent_chunked']} "
                    f"no_mwt={g['long_form_no_mwt']} lemma_copy={g['long_form_lemma_copy']} {why}")
            print(line, flush=True)
            summary.append(line)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        del seg, parser
    print("\n===== SUMMARY")
    for line in summary:
        print(line)
    bad = sum(1 for line in summary if not line.startswith("PASS"))
    print(f"\n{len(summary) - bad} passed, {bad} not passed")


if __name__ == "__main__":
    main()
