"""Lemma lexicon veto (udmono/lexicon.py): known check (whole lemma / every piece between markers), choice among beam
candidates, JSON round trip. Pure Python: python tests/test_lexicon.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from udmono.lexicon import Lexicon, code_of  # noqa: E402

pieces = Lexicon(["hoito#työ", "talo", "_", "Helsinki"], "#")
assert pieces.known("työ#talo") and pieces.known("HELSINKI") and pieces.known("hoito")
assert not pieces.known("talo#porko") and not pieces.known("_") and not pieces.known("#")
assert pieces.choose([("porko", -1.0), ("poro", -2.5), ("talo", -3.0)]) == "talo"  # within t=3 of the best
assert pieces.choose([("porko", -1.0), ("talo", -5.0)]) is None                     # too far: keep greedy
assert pieces.choose([("talo", -0.1)]) == "talo" and pieces.choose([]) is None
assert pieces.choose([("x", 0), ("y", -0.1), ("z", -0.2), ("w", -0.3), ("v", -0.4), ("talo", -0.5)]) is None  # k=5
whole = Lexicon(["Talo", "hoito#työ"])
assert whole.known("talo") and whole.known("hoito#työ") and not whole.known("työ")
rt = Lexicon.from_json(pieces.to_json())
assert rt.lemmas == pieces.lemmas and rt.markers == "#" and rt.known("työ#talo")
assert code_of("/x/UD_Finnish-TDT/fi_tdt-ud-train.conllu") == "fi_tdt"
print("test_lexicon OK")
