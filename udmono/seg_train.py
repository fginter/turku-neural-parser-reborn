"""Train the segmenter: python -m udmono.seg_train --encoder FacebookAI/xlm-roberta-large --train X.conllu --dev Y.conllu --out DIR

Learns sentence and token boundaries from raw text: the release's *-ud-train.txt (next to each .conllu) is aligned
to its tokens (rawtext.align), giving one label per character. Training samples random windows of the training
text with noise (segment.augment); selection is on the mean of dev Tokens and Sentences F1, computed by segmenting
the whole dev .txt and scoring with the official script. Output in DIR: seg.pt, seg_config.json, seg_train.log,
seg_scores.json.
"""
import argparse
import logging
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from .precision import autocast
from . import conll18_ud_eval as ude
from .conllu import read_conllu, write_conllu
from .data import Aligner, load_json, save_json
from .rawtext import RawDoc, align, char_labels
from .segment import build_model, decode, predict_doc, prepare, punct_end_rate, sample, to_conllu

SEG_METRICS = ["Tokens", "Sentences", "Words"]


def load_split(conllu):
    """X.conllu -> (text of X.txt, per-char labels from aligning the CoNLL-U tokens to it)."""
    text = open(conllu[:-len(".conllu")] + ".txt", encoding="utf-8").read()
    return text, char_labels(len(text), align(text, read_conllu(conllu)))


log = logging.getLogger("udmono")
SEG_SLICE_CHARS = 200_000  # guard: huge documents are labelled slice by slice (bounded memory)


def slice_bounds(text, size=SEG_SLICE_CHARS):
    """Cut points covering text in slices of <= size chars, preferring a blank line, then any whitespace, in the
    last fifth of each slice; a hard cut only if there is none. No character is skipped."""
    cuts, a, n = [0], 0, len(text)
    while n - a > size:
        lo, hi = a + size * 4 // 5, a + size
        c = text.rfind("\n\n", lo, hi)  # search window: the last fifth of the slice
        if c < 0:
            c = next((i for i in range(hi - 1, lo - 1, -1) if text[i].isspace()), hi)
        a = max(c, a + 1)
        cuts.append(a)
    return cuts + [n]


def segment_text(model, aligner, text):
    """Raw text -> token-only Sentences (segmenter output, flat placeholder trees)."""
    return to_conllu(text, decode(text, segment_labels(model, aligner, text)))


def segment_labels(model, aligner, text):
    """Per-char O/T/S labels for a whole document (labelled slice by slice)."""
    n_sub = model.cfg["max_len"] - len(aligner.prefix) - len(aligner.suffix)  # subwords per window
    lab = bytearray()
    cuts = slice_bounds(text)
    if len(cuts) > 2:
        log.warning("document of %d chars segmented in %d slices", len(text), len(cuts) - 1)
    for a, b in zip(cuts, cuts[1:]):
        doc = prepare(RawDoc(text[a:b], aligner.tok))
        lab += predict_doc(model, doc, aligner.prefix, aligner.suffix, aligner.tok.pad_token_id or 0, n_sub=n_sub)
    return lab


def eval_seg(model, aligner, conllu, out):
    """Segment X.txt next to X.conllu, write the result to out and score it against X.conllu (SEG_METRICS)."""
    text = open(conllu[:-len(".conllu")] + ".txt", encoding="utf-8").read()
    write_conllu(segment_text(model, aligner, text), out)
    r = ude.evaluate(ude.load_conllu_file(conllu), ude.load_conllu_file(out))
    return {m: 100 * r[m].f1 for m in SEG_METRICS}


def save_model(model, out):
    """Write seg.pt (LoRA + segmenter head; not the frozen base encoder) and seg_config.json to out."""
    os.makedirs(out, exist_ok=True)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable or not k.startswith("encoder.")}
    torch.save(sd, os.path.join(out, "seg.pt"))
    save_json(model.cfg, os.path.join(out, "seg_config.json"))


def load_model(path, device):
    """A segmenter run directory -> (model, Aligner) in eval mode on device."""
    from transformers import AutoTokenizer
    cfg = load_json(os.path.join(path, "seg_config.json"))
    model = build_model(cfg)
    model.cfg = cfg
    missing, unexpected = model.load_state_dict(torch.load(os.path.join(path, "seg.pt"), map_location="cpu"), strict=False)
    assert not [k for k in missing if not k.startswith("encoder.")] and not unexpected
    return model.to(device).eval(), Aligner(AutoTokenizer.from_pretrained(cfg["encoder"]))


def main(argv=None):
    """Training CLI (see the module docstring): fixed step budget, AdamW + linear warm-up/decay, dev selection."""
    from .cli import NO_COLOR
    ap = argparse.ArgumentParser(**NO_COLOR)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lr-enc", type=float, default=5e-4)
    ap.add_argument("--lr-heads", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--p-aug", type=float, default=0.1)
    ap.add_argument("--punct-drop-max-rate", type=float, default=0.95,
                    help="punctuation-drop augmentation only if fewer train sentence ends are punctuated than this")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "seg_train.log"), "a")

    def p(*x):  # print to stdout and seg_train.log
        s = " ".join(str(y) for y in x)
        print(s, flush=True)
        print(s, file=log, flush=True)

    p("args " + " ".join(f"{k}={v}" for k, v in vars(a).items()))
    from transformers import AutoTokenizer
    aligner = Aligner(AutoTokenizer.from_pretrained(a.encoder))
    text, lab = load_split(a.train)
    # characters per subword, measured on the first 50k chars: sizes the raw slices that sample() cuts
    probe = RawDoc(text[:50000], aligner.tok)
    chars_per_sub = min(50000, len(text)) / max(1, len(probe.ids))
    n_sub = a.max_len - len(aligner.prefix) - len(aligner.suffix)
    p(f"train chars={len(text)} chars/subword={chars_per_sub:.2f} window={n_sub} subwords device={dev}")
    # dropping sentence-final punctuation teaches "a sentence may end without punctuation": only where the treebank
    # itself does that; with nearly always punctuated ends it contradicts the treebank's convention (titles, verse)
    pe = punct_end_rate(text, lab)
    drop_punct = pe < a.punct_drop_max_rate
    p(f"sentence ends with punctuation: {100 * pe:.1f}% -> punctuation-drop augmentation {'on' if drop_punct else 'off'}")

    cfg = {"encoder": a.encoder, "lora_r": a.lora_r, "max_len": a.max_len, "seg_dim": 256}
    model = build_model(cfg).to(dev)
    model.cfg = cfg
    enc_params = [q for n, q in model.named_parameters() if q.requires_grad and n.startswith("encoder.")]
    head_params = [q for n, q in model.named_parameters() if q.requires_grad and not n.startswith("encoder.")]
    p(f"trainable encoder params={sum(q.numel() for q in enc_params):,} heads={sum(q.numel() for q in head_params):,}")
    opt = torch.optim.AdamW([{"params": enc_params, "lr": a.lr_enc}, {"params": head_params, "lr": a.lr_heads}],
                            weight_decay=0.01)
    warm = max(1, int(0.05 * a.max_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (a.max_steps - s) / max(1, a.max_steps - warm)))
    pad_id = aligner.tok.pad_token_id or 0

    best, best_step, run, t0 = -1.0, 0, None, time.time()
    # ---- training loop: every step draws fresh random windows (no epochs) ----
    for step in range(1, a.max_steps + 1):
        model.train()
        batch = []
        while len(batch) < a.batch_size:
            s = sample(text, lab, aligner.tok, n_sub, chars_per_sub, rng, a.p_aug, drop_punct=drop_punct)
            if s:
                batch.append(s)
        with autocast(dev):
            logits, cmask = model([(ids, f) for ids, f, _ in batch], aligner.prefix, aligner.suffix, pad_id)
        C = logits.size(1)
        y = torch.tensor([yy + [-100] * (C - len(yy)) for _, _, yy in batch], device=dev)  # padded chars: ignored
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        if not torch.isfinite(loss):
            p(f"step {step}: non-finite loss, skipping")
            opt.zero_grad(set_to_none=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        if step % 50 == 0:
            p(f"step {step} loss={run:.4f} {time.time() - t0:.0f}s")
        if step % a.eval_every == 0 or step == a.max_steps:
            m = eval_seg(model, aligner, a.dev, os.path.join(a.out, "dev.seg.conllu"))
            score = (m["Tokens"] + m["Sentences"]) / 2
            p(f"EVAL step {step} " + " ".join(f"{k}={m[k]:.2f}" for k in SEG_METRICS) + f" sel={score:.2f}")
            if score > best:
                best, best_step = score, step
                save_model(model, a.out)
                p(f"  saved best (sel={best:.2f})")
    p(f"done. best sel={best:.2f} at step {best_step}")
    model, aligner = load_model(a.out, dev)
    m = eval_seg(model, aligner, a.dev, os.path.join(a.out, "dev.seg.conllu"))
    p("FINAL dev " + " ".join(f"{k}={m[k]:.2f}" for k in SEG_METRICS))
    save_json({"dev": m}, os.path.join(a.out, "seg_scores.json"))


if __name__ == "__main__":
    main()
