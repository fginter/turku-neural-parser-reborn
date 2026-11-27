"""Streaming cut points (formats.chunk_bounds) and the per-piece readers, without models (standard library only;
runs anywhere; with torch installed it also compares against seg_train.slice_bounds).
python tests/test_chunks.py"""
import io
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from udmono import formats
from udmono.conllu import read_conllu, write_conllu

fails = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail if not cond else ''}")
    if not cond:
        fails.append(name)


def pieces(text, cuts):
    return [text[a:b] for a, b in zip(cuts, cuts[1:])]


def basic(name, text, cuts, size, max_over=0):
    """Cuts start at 0, end at len, strictly increase; pieces concatenate to the text; no piece is longer than
    size + max_over."""
    ok = cuts[0] == 0 and cuts[-1] == len(text) and all(a < b for a, b in zip(cuts, cuts[1:]))
    ok = ok and "".join(pieces(text, cuts)) == text
    long = max((b - a for a, b in zip(cuts, cuts[1:])), default=0)
    check(f"{name}: cover", ok, str(cuts[:5]))
    check(f"{name}: piece size", long <= size + max_over, f"{long} > {size + max_over}")


rng = random.Random(1)
WORDS = "talo on iso . ja kissa juoksi pois ! mutta miksi ? koira söi".split()


def sentence():
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 15)))


def text_doc(n_par=200, comments=False):
    """Paragraphs of lines; optionally '# ' comment lines (sometimes several, sometimes with a blank line after)."""
    out = []
    for _ in range(n_par):
        for _ in range(rng.randint(1, 4)):
            if comments and rng.random() < 0.3:
                out.append("".join(f"# key{rng.randint(0, 9)} = v\n" for _ in range(rng.randint(1, 3))))
                if rng.random() < 0.2:
                    out.append("\n")
            out.append(sentence() + ("\n" if rng.random() < 0.7 else " "))
        out.append("\n" * rng.randint(1, 2))
    return "".join(out)


def slice_bounds_ref(text, size):
    """seg_train.slice_bounds (the segmenter's own slicing), or a copy of its logic without torch."""
    try:
        from udmono.seg_train import slice_bounds
        return slice_bounds(text, size)
    except ImportError:
        cuts, a, n = [0], 0, len(text)
        while n - a > size:
            lo, hi = a + size * 4 // 5, a + size
            c = text.rfind("\n\n", lo, hi)
            if c < 0:
                c = next((i for i in range(hi - 1, lo - 1, -1) if text[i].isspace()), hi)
            a = max(c, a + 1)
            cuts.append(a)
        return cuts + [n]


# 1) text: same cut points as the segmenter's slices; size bound; short input = one piece
for size in (300, 1000, 5000):
    t = text_doc()
    cuts = formats.chunk_bounds(t, "text", size)
    basic(f"text size={size}", t, cuts, size)
    check(f"text size={size}: = slice_bounds", cuts == slice_bounds_ref(t, size))
check("text: short input one piece", formats.chunk_bounds("abc def", "text", 100) == [0, 7])
check("text: empty input", formats.chunk_bounds("", "text", 100) == [0])
t = "x" * 2500  # no whitespace at all: hard cuts, no character lost
basic("text no whitespace", t, formats.chunk_bounds(t, "text", 1000), 1000)

# 2) text with comment lines: comments stay with the text after them; cuts at line ends when there are any
for size in (300, 1000):
    t = text_doc(comments=True)
    cuts = formats.chunk_bounds(t, "text", size, comment_lines=True)
    basic(f"text+comments size={size}", t, cuts, size)
    bad = []
    for k, p in enumerate(pieces(t, cuts)[:-1]):
        lines = [l for l in p.splitlines() if l.strip()]
        if lines and formats.is_comment(lines[-1].rstrip()) and not all(formats.is_comment(l) for l in lines):
            bad.append(k)  # a piece ends with a comment that belongs to the next piece's first sentence
    check(f"text+comments size={size}: no comment left at a piece end", not bad, str(bad[:5]))
    in_comment = [c for c in cuts[1:-1] if formats.is_comment(t[t.rfind("\n", 0, c) + 1:c + 1].rstrip())]
    check(f"text+comments size={size}: no cut inside a comment line", not in_comment, str(in_comment[:5]))
    # the pieces' text blocks, comments included, are the whole text's: same comments before the same text
    def groups(chunks):
        out = []
        for p in chunks:
            for com, block in formats.split_text_blocks(p, True):
                if com:
                    out.append((tuple(com), block.split()[:1]))
        return out
    check(f"text+comments size={size}: comments attach as in the whole text", groups(pieces(t, cuts)) == groups([t]))

# 3) line formats: cuts at line starts; read_lines over pieces (first/any_blank) == read_lines over the whole input
for size, blanks in ((300, True), (1000, True), (500, False)):
    t = text_doc(comments=True)
    if not blanks:
        t = "\n".join(l for l in t.splitlines() if l.strip()) + "\n"
    cuts = formats.chunk_bounds(t, "lines", size, comment_lines=True)
    basic(f"lines size={size} blanks={blanks}", t, cuts, size, max_over=max(map(len, t.splitlines())))
    check(f"lines size={size}: cuts at line starts", all(t[c - 1] == "\n" for c in cuts[1:-1]))
    anyb = formats.has_blank_lines(t)
    rows = [r for k, p in enumerate(pieces(t, cuts)) for r in formats.read_lines(p, True, first=k == 0, any_blank=anyb)]
    check(f"lines size={size} blanks={blanks}: rows == whole", rows == formats.read_lines(t, True))
t = "a\n" + "y" * 3000 + "\nb\n"  # a line longer than the piece size: never cut inside it
cuts = formats.chunk_bounds(t, "lines", 1000, comment_lines=True)
basic("lines long line", t, cuts, 1000, max_over=3000)
check("lines long line: kept whole", any("y" * 3000 in p for p in pieces(t, cuts)), str(cuts))
t = "".join(f"# c{i}\n" for i in range(300)) + "lause\n"  # all comments up to the window: cut anyway, nothing lost
cuts = formats.chunk_bounds(t, "lines", 500, comment_lines=True)
basic("lines only comments", t, cuts, 500)

# 4) CoNLL-U: cuts only after a blank line; reading the pieces == reading the whole
def conllu_doc(n):
    out = []
    for i in range(n):
        toks = [rng.choice(WORDS) for _ in range(rng.randint(1, 12))]
        out.append(f"# sent_id = {i + 1}\n# text = {' '.join(toks)}\n" + "".join(
            f"{j + 1}\t{w}\t{w}\tX\t_\t_\t{0 if j == 0 else 1}\t{'root' if j == 0 else 'dep'}\t_\t_\n"
            for j, w in enumerate(toks)) + "\n")
    return "".join(out)


def as_conllu(sents):
    f = io.StringIO()
    write_conllu(sents, f)
    return f.getvalue()


t = conllu_doc(300)
for size in (500, 3000):
    cuts = formats.chunk_bounds(t, "conllu", size)
    longest_sent = max(len(s) + 1 for s in t.split("\n\n"))
    basic(f"conllu size={size}", t, cuts, size, max_over=longest_sent)
    check(f"conllu size={size}: cuts after blank lines", all(t[c - 2:c] == "\n\n" for c in cuts[1:-1]))
    got = [s for p in pieces(t, cuts) for s in read_conllu(io.StringIO(p))]
    check(f"conllu size={size}: sentences == whole", as_conllu(got) == as_conllu(read_conllu(io.StringIO(t))))

# 5) finalize: sent_ids continue across pieces
s = read_conllu(io.StringIO("1\ta\ta\tX\t_\t_\t0\troot\t_\t_\n\n1\tb\tb\tX\t_\t_\t0\troot\t_\t_\n\n"))
formats.finalize(s, start=41)
check("finalize start", [c for x in s for c in x.comments if "sent_id" in c] == ["# sent_id = 42", "# sent_id = 43"])

print(f"CHUNKS {'PASS' if not fails else 'FAIL'} ({len(fails)} failed)")
sys.exit(1 if fails else 0)
