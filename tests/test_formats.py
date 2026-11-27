"""Input formats and metadata through the Python API and the CLI (needs models; run on a GPU node).
python tests/test_formats.py --seg DIR --parser DIR --gold-conllu fi_tdt-ud-dev.conllu"""
import argparse
import io
import os
import subprocess
import sys

sys.path.insert(0, os.getcwd())
from udmono import conll18_ud_eval as ude
from udmono.api import Pipeline
from udmono.conllu import read_conllu

ap = argparse.ArgumentParser()
ap.add_argument("--seg", required=True)
ap.add_argument("--parser", required=True)
ap.add_argument("--gold-conllu", required=True)
a = ap.parse_args()
p = Pipeline(parser=a.parser, seg=a.seg)
fails = []


def ok(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}", flush=True)
    if not cond:
        fails.append(name)


def valid(sents):
    try:
        ude.load_conllu(io.StringIO(p.to_string(sents)))
        return True
    except Exception as e:  # noqa: BLE001
        print("   invalid:", e)
        return False


nows = lambda s: "".join(s.split())
comments = lambda s: [c for c in s.comments]

# 1) text with comment lines and paragraphs
txt = ("# newdoc id = doc1\n# source = test\nTämä on ensimmäinen lause. Tämä on toinen.\n\n"
       "Uusi kappale alkaa tästä.\n# speaker = B\nViimeinen lause tulee tässä.\n# trailing = yes\n")
out = p.parse_text(txt, comment_lines=True)
body = "".join(l for l in txt.splitlines(keepends=True) if not l.startswith("# "))
ok("text: valid", valid(out))
ok("text: chars kept", "".join(nows(t.form) for s in out for t in s.tokens) == nows(body))
ok("text: newdoc+source on first", out[0].comments[:3] == ["# newdoc id = doc1", "# newpar", "# source = test"],
   str(out[0].comments))
ok("text: newpar after blank line", any("# newpar" in s.comments and s.tokens[0].form == "Uusi" for s in out))
ok("text: speaker on its sentence", any("# speaker = B" in s.comments and s.tokens[0].form == "Viimeinen" for s in out))
ok("text: trailing comment kept", "# trailing = yes" in out[-1].comments)
ok("text: comments not parsed as text", not any(t.form == "#" for s in out for t in s.tokens))
out = p.parse_text("# not a comment here\nLause.", comment_lines=False)
ok("text: without --comment-lines '#' is text", out[0].tokens[0].form == "#")

# 2) sentences: one sentence per line, no splitting
lines = ["Tämä on lause. Ja tämä jatkuu samalla rivillä!", "Toinen rivi", "Kolmas rivi. Neljäs."]
out = p.parse_sentences(lines, metadata=[{"id": "a"}, None, ["# id = c"]])
ok("sentences: one per line", len(out) == 3, str(len(out)))
ok("sentences: chars kept per line", all("".join(nows(t.form) for t in s.tokens) == nows(l) for s, l in zip(out, lines)))
ok("sentences: metadata", out[0].comments[0] == "# id = a" and out[2].comments[0] == "# id = c")
ok("sentences: valid", valid(out))

# 3) tokenized: tokens exactly as given
toks = [["Hello", ",", "world", "!"], "Kissa istuu puussa .", ["can't", "stop"]]
out = p.parse_tokenized(toks, metadata=[{"src": "x"}, None, None])
ok("tokenized: tokens as given", [[t.form for t in s.tokens] for s in out] ==
   [["Hello", ",", "world", "!"], ["Kissa", "istuu", "puussa", "."], ["can't", "stop"]])
ok("tokenized: metadata + text", out[0].comments[0] == "# src = x" and out[0].comments[-1] == "# text = Hello , world !")
ok("tokenized: valid", valid(out))

# 4) conllu: keep options
gold = read_conllu(a.gold_conllu)[:200]
g = io.StringIO()
from udmono.conllu import write_conllu
write_conllu(gold, g)
gtxt = g.getvalue()
out = p.parse_conllu(gtxt, keep=["misc"])
ok("conllu keep=misc: comments identical", [s.comments for s in out] == [s.comments for s in gold])
ok("conllu keep=misc: tokens identical", [[t.form for t in s.tokens] for s in out] == [[t.form for t in s.tokens] for s in gold])
ok("conllu keep=misc: token MISC identical", [[t.misc or "_" for t in s.tokens] for s in out] == [[t.misc or "_" for t in s.tokens] for s in gold])
ok("conllu keep=misc: valid", valid(out))
full = ["words", "upos", "xpos", "feats", "lemma", "tree", "deps", "misc"]
out = p.parse_conllu(gtxt, keep=full)
o_str = p.to_string(out)
ok("conllu keep=all: output byte-identical to input", o_str == gtxt,
   "" if o_str == gtxt else next(f"first diff: {x!r} vs {y!r}" for x, y in zip(o_str.splitlines(), gtxt.splitlines()) if x != y))
out = p.parse_conllu(gtxt, keep=["words"])
ok("conllu keep=words: word split equals input", [[w.form for w in s.words] for s in out] == [[w.form for w in s.words] for s in gold])
try:
    p.parse_conllu(gtxt, keep=["bogus"])
    ok("conllu: unknown keep rejected", False)
except ValueError:
    ok("conllu: unknown keep rejected", True)

# 5) CLI: stdin -> stdout for each line format
for fmt, inp in [("tokenized", "# id = 1\nKissa istuu .\n\nKoira haukkuu .\n"),
                 ("sentences", "# id = 1\nKissa istuu. Se on iso.\nKoira haukkuu\n"),
                 ("text", "Kissa istuu. Koira haukkuu.\n")]:
    r = subprocess.run([sys.executable, "-m", "udmono", "parse", "--parser", a.parser, "--seg", a.seg, "--input-format", fmt],
                       input=inp.encode(), capture_output=True)
    outs = read_conllu(io.StringIO(r.stdout.decode()))
    ok(f"cli {fmt}: stdin->stdout", r.returncode == 0 and len(outs) == 2, f"rc={r.returncode} n={len(outs)} "
       + r.stderr.decode()[-200:].replace("\n", " | ") if r.returncode else "")
r = subprocess.run([sys.executable, "-m", "udmono", "parse", "--parser", a.parser, "--input-format", "text"], input=b"x",
                   capture_output=True)
ok("cli: text without --seg is a usage error", r.returncode == 2)

# 6) streaming: small pieces must give the same document as one piece (chars, continuous sent_ids, paragraphs) and
# nearly the same analysis (only the segmenter's context at piece cuts and the parser's batch mix differ)
def agree(ref, hyp):
    """conll18 F1 of hyp against ref (both Documents/lists of Sentences)."""
    r = ude.evaluate(ude.load_conllu(io.StringIO(p.to_string(ref))), ude.load_conllu(io.StringIO(p.to_string(hyp))))
    return {m: 100 * r[m].f1 for m in ("Tokens", "Sentences", "LAS")}


sent_ids = lambda doc: [c for s in doc for c in s.comments if c.startswith("# sent_id = ")]
newpars = lambda doc: sum("# newpar" in s.comments for s in doc)
dev_txt = open(a.gold_conllu[:-len(".conllu")] + ".txt", encoding="utf-8").read()
whole = p.parse_text(dev_txt)
parts = list(p.stream(dev_txt, chunk_chars=20000))
streamed = [s for d in parts for s in d]
ok("stream text: several pieces", len(parts) >= len(dev_txt) // 20000, str(len(parts)))
ok("stream text: chars kept", "".join(nows(t.form) for s in streamed for t in s.tokens) == nows(dev_txt))
ok("stream text: sent_ids continuous", sent_ids(streamed) == [f"# sent_id = {i + 1}" for i in range(len(streamed))])
ok("stream text: newpars", abs(newpars(streamed) - newpars(whole)) <= len(parts), f"{newpars(streamed)} vs {newpars(whole)}")
m = agree(whole, streamed)
ok("stream text: agrees with one piece", m["Tokens"] >= 99.9 and m["Sentences"] >= 98 and m["LAS"] >= 98, str(m))
ok("stream text: valid", valid(streamed))
ok("stream text: parse_text == stream at default size", p.to_string(whole) == p.to_string(
    [s for d in p.stream(dev_txt) for s in d]))

parts = list(p.stream(gtxt, "conllu", keep=["misc"], chunk_chars=5000))
streamed = [s for d in parts for s in d]
ref = p.parse_conllu(gtxt, keep=["misc"])
ok("stream conllu: several pieces", len(parts) > 1, str(len(parts)))
ok("stream conllu: tokens and comments as input", [([t.form for t in s.tokens], s.comments) for s in streamed]
   == [([t.form for t in s.tokens], s.comments) for s in gold])
m = agree(ref, streamed)
ok("stream conllu: agrees with one piece", m["LAS"] >= 99, str(m))

lines_in = "".join(("\n" if i % 7 == 0 else "") + ("# n = %d\n" % i if i % 5 == 0 else "")
                   + " ".join(t.form for t in s.tokens) + "\n" for i, s in enumerate(gold))
for fmt in ("sentences", "tokenized"):
    ref = p.parse_lines(lines_in, fmt)
    streamed = [s for d in p.stream(lines_in, fmt, chunk_chars=1500) for s in d]
    ok(f"stream {fmt}: one sentence per line", len(streamed) == len(gold) == len(ref), f"{len(streamed)} {len(ref)}")
    ok(f"stream {fmt}: comments, newpars and sent_ids as one piece",
       [s.comments for s in streamed] == [s.comments for s in ref])
    ok(f"stream {fmt}: tokens as one piece" if fmt == "tokenized" else f"stream {fmt}: valid",
       [[t.form for t in s.tokens] for s in streamed] == [[t.form for t in s.tokens] for s in ref]
       if fmt == "tokenized" else valid(streamed))

out_path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"udmono_stream_{os.getpid()}.conllu")
r = subprocess.run([sys.executable, "-m", "udmono", "parse", "--parser", a.parser, "--seg", a.seg, "--chunk-chars",
                    "20000", "-o", out_path, "--gold", a.gold_conllu], input=dev_txt.encode(), capture_output=True)
outs = read_conllu(out_path) if r.returncode == 0 else []
ok("cli stream: --chunk-chars, -o, --gold", r.returncode == 0 and len(outs) > 1000 and "RAW " in r.stderr.decode(),
   r.stderr.decode()[-300:].replace("\n", " | "))

# 7) CLI batch mode: several files, one model load; FILE -> FILE_parsed.conllu(.gz), in --outdir or next to FILE
import gzip
import shutil
import tempfile
tmp = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
open(f"{tmp}/a.txt", "w", encoding="utf-8").write("Kissa istuu. Koira haukkuu.\n")
with gzip.open(f"{tmp}/b.txt.gz", "wt", encoding="utf-8") as f:
    f.write(dev_txt[:5000])
cli = [sys.executable, "-m", "udmono", "parse", "--parser", a.parser, "--seg", a.seg]
r = subprocess.run(cli + [f"{tmp}/a.txt", f"{tmp}/b.txt.gz", "--outdir", f"{tmp}/out", "--chunk-chars", "2000"],
                   capture_output=True)
names = sorted(os.listdir(f"{tmp}/out")) if os.path.isdir(f"{tmp}/out") else []
ok("cli batch: --outdir names", r.returncode == 0 and names == ["a_parsed.conllu", "b_parsed.conllu.gz"],
   f"rc={r.returncode} {names} " + r.stderr.decode()[-300:].replace("\n", " | "))
def gunzip(path):
    """Text of a gzipped file, or None if it is not gzipped."""
    try:
        return gzip.open(path, "rt", encoding="utf-8").read()
    except OSError:
        return None


if names == ["a_parsed.conllu", "b_parsed.conllu.gz"]:
    txt_b = gunzip(f"{tmp}/out/b_parsed.conllu.gz")
    ok("cli batch: .gz in -> .gz out", txt_b is not None)
    got_b = read_conllu(io.StringIO(txt_b or ""))
    ok("cli batch: .gz output has all text", "".join(nows(t.form) for s in got_b for t in s.tokens)
       == nows(dev_txt[:5000]))
    ok("cli batch: plain file", len(read_conllu(f"{tmp}/out/a_parsed.conllu")) == 2)
r = subprocess.run(cli + [f"{tmp}/a.txt", f"{tmp}/b.txt.gz"], capture_output=True)
ok("cli batch: next to the inputs", r.returncode == 0 and os.path.isfile(f"{tmp}/a_parsed.conllu")
   and os.path.isfile(f"{tmp}/b_parsed.conllu.gz") and not any(n.endswith(".part") for n in os.listdir(tmp)))
r = subprocess.run(cli + [f"{tmp}/a.txt", "-o", f"{tmp}/single.conllu.gz"], capture_output=True)
single = gunzip(f"{tmp}/single.conllu.gz") if r.returncode == 0 else None
ok("cli: -o FILE.gz is gzipped", single is not None and len(read_conllu(io.StringIO(single))) == 2)
for bad, why in (([f"{tmp}/a.txt", f"{tmp}/b.txt.gz", "-o", "x"], "-o with several inputs"),
                 ([f"{tmp}/a.txt", f"{tmp}/missing.txt"], "missing input"),
                 ([f"{tmp}/a.txt", f"{tmp}/out/../a.txt", "--outdir", f"{tmp}/o2"], "two inputs, one output name")):
    r = subprocess.run(cli + bad, capture_output=True)
    ok(f"cli batch: usage error: {why}", r.returncode == 2, r.stderr.decode()[-200:])
shutil.rmtree(tmp)

print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
