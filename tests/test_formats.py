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

print(f"\n{'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
