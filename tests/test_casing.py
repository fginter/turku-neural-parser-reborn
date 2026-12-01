"""udmono/casing.py: lowercasing, casing classes, restoration and gold classes (round trips)."""
import os
import sys
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from udmono.casing import CLASSES, char_feats, gold, lower, restore  # noqa: E402


def main():
    assert lower("Öitä") == ("öitä", [0, 1, 2, 3])
    lo, orig = lower("İstanbul")
    assert lo == "i̇stanbul" and orig[:3] == [0, 0, 1], (lo, orig)
    assert lower("ΟΔΟΣ")[0] == "οδος" and lower("ΟΔΟΣ.")[0] == "οδος."  # final sigma
    assert lower("ΣΑ")[0] == "σα"
    cases = [  # (lemma, form, class)
        ("yö", "Öitä", "asis"), ("yö", "ÖITÄ", "asis"), ("Helsinki", "HELSINGISSÄ", "title"),
        ("Helsinki", "Helsingissä", "title"), ("EU", "EU:n", "upper"), ("NATO", "Natoon", "upper"),
        ("iPhone", "iPhonen", "form"), ("hÉireann", "hÉireann", "form"), ("İstanbul", "İstanbul'da", "title"),
        ("Straße", "STRASSE", "title"), ("OmaHyvinvointi", "OmaHyvinvointi", "form"),
    ]
    for lemma, form, cls in cases:
        tgt, k = gold(lemma, form)
        assert CLASSES[k] == cls, (lemma, form, CLASSES[k])
        assert restore(tgt, CLASSES[k], form) == lemma, (lemma, form, tgt, k)
        assert tgt == lower(lemma)[0]
    tgt, k = gold("iPhone", "IPHONEN")  # no class reproduces it: original target, asis
    assert (tgt, k) == ("iPhone", 0)
    assert restore("i̇stanbul", "title", "x") == unicodedata.normalize("NFC", "İstanbul")
    assert char_feats("Ö")[0] != char_feats("ö")[0] and char_feats("Ö")[1] == char_feats("ö")[1]
    assert char_feats("Я")[1] != char_feats("a")[1]
    print("test_casing OK")


if __name__ == "__main__":
    main()
