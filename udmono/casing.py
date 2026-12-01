"""Case-invariant lemmatization: the lemma decoder reads the lowercased form and writes a lowercased lemma; a casing
class, predicted separately, restores the lemma's casing.

  lower(s)         per character lowercasing (a character may become several: 'İ' -> 'i' + U+0307), plus Greek final
                   sigma; returns the string and, per output character, the index of the input character it came from
  char_feats(ch)   (Unicode general category id, script bucket id) of an ORIGINAL character: after lowercasing every
                   letter is 'Ll', so the decoder learns where the capitals were from these features
  CLASSES          asis (the decoder output unchanged: lowercase lemmas, and examples no class can reproduce, which are
                   trained on their original-case target), title (Helsinki), upper (NATO), form (the form's per-letter
                   casing, position by position: iPhone, hÉireann)
  restore(s, c, form)  apply class c; NFC-normalize whenever a class changed the string (Turkish 'i' + U+0307 -> 'İ')
  gold(lemma, form)    (target, class): the first class (in CLASSES order) whose restore(lower(lemma)) reproduces
                       the lemma exactly; else (lemma, asis)
"""
import functools
import unicodedata
import zlib

CLASSES = ("asis", "title", "upper", "form")
CATEGORIES = ("Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Mc", "Me", "Nd", "Nl", "No", "Pc", "Pd", "Ps", "Pe", "Pi", "Pf",
              "Po", "Sm", "Sc", "Sk", "So", "Zs", "Zl", "Zp", "Cc", "Cf", "Cs", "Co", "Cn")
N_CAT = len(CATEGORIES) + 1  # id 0: no character (task tag, UPOS/FEATS tags, padding)
N_SCRIPT = 64                # script buckets; id 0: no character
_CAT = {c: i + 1 for i, c in enumerate(CATEGORIES)}


@functools.lru_cache(maxsize=65536)
def char_feats(ch):
    """(category id, script bucket id) of a character. Script = the first word of its Unicode name (LATIN, CYRILLIC,
    GREEK, CJK, HANGUL, ...), hashed into N_SCRIPT - 1 buckets; characters without a name share bucket 1."""
    try:
        script = unicodedata.name(ch).split()[0]
    except ValueError:
        script = ""
    return _CAT.get(unicodedata.category(ch), 0), 1 + zlib.crc32(script.encode()) % (N_SCRIPT - 1)


def lower(s):
    """(lowercased string, origin index per output character)."""
    out, orig = [], []
    for i, ch in enumerate(s):
        lo = ch.lower()
        if ch == "Σ" and i > 0 and s[i - 1].isalpha() and (i + 1 == len(s) or not s[i + 1].isalpha()):
            lo = "ς"
        out.append(lo)
        orig.extend([i] * len(lo))
    return "".join(out), orig


def restore(s, cls, form):
    if cls == "asis" or not s:
        return s
    if cls == "title":
        r = s[0].upper() + s[1:]
    elif cls == "upper":
        r = s.upper()
    else:  # form: the form's casing position by position; beyond the form's length lowercase
        r = "".join(c.upper() if i < len(form) and form[i].isupper() else c for i, c in enumerate(s))
    return unicodedata.normalize("NFC", r)


def gold(lemma, form):
    """(decoder target, class id) for a gold lemma."""
    lo = lower(lemma)[0]
    if lo == lemma:
        return lo, 0
    for k in range(1, len(CLASSES)):
        if restore(lo, CLASSES[k], form) == lemma:
            return lo, k
    return lemma, 0
