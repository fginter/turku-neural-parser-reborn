"""Lemma probe for a parser run dir: problem words in sentence context (gold tokens) and context-free with given
tags (model.lemmatize_words). python tests/lemma_probe.py RUN_DIR"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from udmono.api import Pipeline

p = Pipeline(parser=sys.argv[1])
SENTS = ["Turun yliopistossa kehitetty jäsennin analysoi tekstin .",
         "Turun yliopistossa kehitetty kirjoitin analysoi tekstin .",
         "Ostin uuden kirjoittimen ja jäsentimen .",
         "Kirjoitin eilen pitkän kirjeen .",
         "Puhelin soi ja laskin putosi lattialle ."]
for s in p.parse_tokenized(SENTS):
    print("PROBE-CTX " + " ".join(f"{w.form}/{w.lemma}/{w.upos}" + (f"/{w.feats}" if "Case" in w.feats else "")
                                  for w in s.words))
model, _ = p.parser()
NOM, GEN = "Case=Nom|Number=Sing", "Case=Gen|Number=Sing"
TRIPLES = [("jäsennin", "NOUN", NOM), ("jäsennin", None, None), ("jäsentimen", "NOUN", GEN),
           ("kirjoitin", "NOUN", NOM), ("kirjoitin", "VERB", "Mood=Ind|Number=Sing|Person=1|Tense=Past|VerbForm=Fin|Voice=Act"),
           ("kirjoittimen", "NOUN", GEN), ("puhelin", "NOUN", NOM), ("laskin", "NOUN", NOM), ("avain", "NOUN", NOM),
           ("sytytin", "NOUN", NOM), ("keitin", "NOUN", NOM), ("jäähdytin", "NOUN", NOM)]
for t, lem in zip(TRIPLES, model.lemmatize_words(TRIPLES)):
    print(f"PROBE-FREE {t[0]} {t[1]} {t[2]} -> {lem}")
