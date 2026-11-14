"""Restore the FORM of tokens Stanza replaced with '<UNK>' (its tokenizer does this for overlong tokens, e.g. long
URLs), from the start_char/end_char offsets Stanza keeps in MISC. Without this the official scorer refuses the file
('concatenation of tokens ... differ'). Only FORM is restored; LEMMA etc. stay as Stanza produced them.
python3 tools/stanza_fix_unk.py <stanza.conllu> <input.txt> > fixed.conllu   (stderr: number of tokens restored)"""
import re
import sys

conllu, txt = sys.argv[1:3]
text = open(txt, encoding="utf-8").read()
n = 0
for line in open(conllu, encoding="utf-8"):
    c = line.rstrip("\n").split("\t")
    if len(c) == 10 and c[1] == "<UNK>":
        m = re.search(r"start_char=(\d+)\|end_char=(\d+)", c[9])
        if m:
            c[1] = text[int(m.group(1)):int(m.group(2))]
            line = "\t".join(c) + "\n"
            n += 1
    sys.stdout.write(line)
print(f"stanza_fix_unk {conllu}: restored {n} <UNK> forms", file=sys.stderr)
