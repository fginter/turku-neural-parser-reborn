"""Train the parser on gold tokens: python -m udmono.train --encoder FacebookAI/xlm-roberta-large --train X --dev Y --out DIR

The frozen recipe (DESIGN.md "Training recipe"): the defaults below are what every released model used; options
exist for development, not tuning. Checkpoint selection is on dev only: every eval_every steps the EMA weights parse
dev, the official scorer scores it, and the best mean of LAS, MLAS and BLEX is saved. --test is development-only:
the release build never passes it, so test data is never seen during training or selection.
Output in DIR: model.pt (trained weights only: LoRA + heads), config.json, vocabs.json, train.log, scores.json, and
lemma_lexicon.json when the lemma lexicon veto helps on dev (udmono/lexicon.py).
"""
import argparse
import math
import os
import random
import sys
import time

import numpy as np
import torch

from .precision import autocast
from . import conll18_ud_eval as ude
from .conllu import read_conllu, write_conllu
from .data import Aligner, Vocabs, batches, save_json, load_json, featurize
from .model import UDModel
from . import lexicon

METRICS = ["Tokens", "Words", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "CLAS", "MLAS", "BLEX"]


def evaluate_files(gold_path, sys_path):
    """Official CoNLL 2018 scores (F1 x 100) of a system file against gold, for METRICS."""
    g = ude.load_conllu_file(gold_path)
    s = ude.load_conllu_file(sys_path)
    r = ude.evaluate(g, s)
    return {m: 100 * r[m].f1 for m in METRICS}


def predict_file(model, aligner, inp, outp, batch_size=64):
    """Re-parse a CoNLL-U file on its own (gold) tokens and write the predictions."""
    model.eval()
    sents = read_conllu(inp)
    dev = model.device
    with autocast(dev):
        pred = model.predict_sentences(sents, aligner, batch_size)
    write_conllu(pred, outp)


def save_model(model, out):
    """Write model.pt, config.json and vocabs.json to out. model.pt holds only what training changed: the LoRA
    weights (the trainable encoder.* parameters) and all heads; the frozen base encoder comes from the Hub."""
    os.makedirs(out, exist_ok=True)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
          if k in trainable or not k.startswith("encoder.")}
    torch.save(sd, os.path.join(out, "model.pt"))
    save_json(model.cfg, os.path.join(out, "config.json"))
    save_json(model.vocabs.to_json(), os.path.join(out, "vocabs.json"))


def load_model(path, device):
    """A run directory -> (UDModel, Aligner) in eval mode on device (base encoder from the Hub + model.pt)."""
    from transformers import AutoTokenizer
    cfg = load_json(os.path.join(path, "config.json"))
    vocabs = Vocabs.from_json(load_json(os.path.join(path, "vocabs.json")))
    model = UDModel(cfg, vocabs)
    sd = torch.load(os.path.join(path, "model.pt"), map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)  # base encoder weights are not in model.pt
    bad = [k for k in missing if not k.startswith("encoder.")]
    assert not bad and not unexpected, (bad, unexpected)
    model.to(device).eval()
    model.lexicon = lexicon.load(path)
    aligner = Aligner(AutoTokenizer.from_pretrained(cfg["encoder"]), cfg.get("max_sub_per_token", 16))
    return model, aligner


def main(argv=None):
    """Training CLI (see the module docstring): build vocabularies, train with AdamW + linear warm-up/decay and EMA,
    select the best EMA checkpoint on dev, then score the saved model on dev (and --test if given)."""
    from .cli import NO_COLOR
    ap = argparse.ArgumentParser(**NO_COLOR)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lr-enc", type=float, default=5e-4)
    ap.add_argument("--lr-heads", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = auto: 25*sqrt(train words), clipped to [2000, 20000]")
    ap.add_argument("--eval-every", type=int, default=0, help="0 = auto")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay of trainable weights; evals score and save "
                    "the EMA weights")
    ap.add_argument("--sub-mask", type=float, default=0.15, help="train: replace input subwords with <mask> at this rate")
    ap.add_argument("--head-dropout", type=float, default=0.33, help="dropout of the arc/label MLPs")
    ap.add_argument("--label-smoothing", type=float, default=0.1, help="on arc and label losses")
    ap.add_argument("--case-aug", type=float, default=0.1, help="train: rewrite a sentence's forms in ALL CAPS / Title "
                    "Case / lowercase at this rate, gold annotation unchanged (udmono/caseaug.py); off for treebanks "
                    "whose lemmas copy the form's casing")
    ap.add_argument("--lemma-lower", type=int, default=1, help="case-invariant lemma decoder: lowercased form in, "
                    "lowercased lemma out, casing restored by a casing head (udmono/casing.py); 0: the r218 decoder")
    ap.add_argument("--overfit", type=int, default=0, help="debug: train and dev on first N train sentences")
    a = ap.parse_args(argv)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a")

    def p(*x):  # print to stdout and train.log
        s = " ".join(str(y) for y in x)
        print(s, flush=True)
        print(s, file=log, flush=True)

    p("args " + " ".join(f"{k}={v}" for k, v in vars(a).items()))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.encoder)
    aligner = Aligner(tok)
    train_sents = read_conllu(a.train)
    dev_path = a.dev
    if a.overfit:
        train_sents = train_sents[:a.overfit]
        dev_path = os.path.join(a.out, "overfit.conllu")
        write_conllu(train_sents, dev_path)
    vocabs = Vocabs().build(train_sents)
    items = [featurize(s, aligner, vocabs) for s in train_sents]
    n_words = sum(len(it.word_tok) for it in items)
    pick = items.__getitem__
    if a.case_aug > 0:
        from .caseaug import CaseAug, lemma_copies_case
        copies, rate, cases = lemma_copies_case(train_sents)
        if copies:
            p(f"case-aug off: lemmas copy the form's casing ({100 * rate:.0f}% of {cases} sentence-initial words)")
        else:
            pick = CaseAug(train_sents, items, lambda s: featurize(s, aligner, vocabs), a.case_aug, a.seed, a.max_len)
            p(f"case-aug p={a.case_aug} (initial-capital lemmas {100 * rate:.0f}% of {cases})")
    # sublinear in data size, clipped: tiny treebanks still get 2000 updates, the largest at most 20000 (a budget)
    max_steps = a.max_steps or int(min(max(25 * math.sqrt(n_words), 2000), 20000))
    eval_every = a.eval_every or max(250, min(1000, max_steps // 20))
    cfg = {"encoder": a.encoder, "lora_r": a.lora_r, "max_len": a.max_len, "max_sub_per_token": 16,
           "sub_mask": a.sub_mask, "label_smoothing": a.label_smoothing, "head_dropout": a.head_dropout,
           "lemma_lower": bool(a.lemma_lower)}
    p(f"train sents={len(items)} words={n_words} steps={max_steps} eval_every={eval_every} "
      f"upos={len(vocabs.upos)} xpos={len(vocabs.xpos)} deprel={len(vocabs.deprel)} feats={len(vocabs.feats)} "
      f"chars={len(vocabs.chars)} device={dev}")

    model = UDModel(cfg, vocabs).to(dev)
    enc_params = [q for n, q in model.named_parameters() if q.requires_grad and n.startswith("encoder.")]
    head_params = [q for n, q in model.named_parameters() if q.requires_grad and not n.startswith("encoder.")]
    p(f"trainable encoder params={sum(q.numel() for q in enc_params):,} heads={sum(q.numel() for q in head_params):,}")
    opt = torch.optim.AdamW([{"params": enc_params, "lr": a.lr_enc}, {"params": head_params, "lr": a.lr_heads}],
                            weight_decay=0.01)
    # learning rate: linear warm-up over the first 5% of steps, then linear decay to 0 at max_steps
    warm = max(1, int(0.05 * max_steps))
    def lr_lambda(s):
        return (s + 1) / warm if s < warm else max(0.0, (max_steps - s) / max(1, max_steps - warm))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # EMA of the trainable weights: smoother than the live weights at the end of a linear-decay schedule, and the
    # selected checkpoints are the EMA ones (evaluation swaps them in, then back)
    ema = {n: q.detach().float().clone() for n, q in model.named_parameters() if q.requires_grad}
    ema_params = [(n, q) for n, q in model.named_parameters() if q.requires_grad]

    def swap_ema():  # exchange live and EMA weights in place (call twice to restore)
        with torch.no_grad():
            for n, q in ema_params:
                tmp = q.detach().float().clone()
                q.copy_(ema[n])
                ema[n] = tmp

    # ---- training loop: epochs of shuffled length-bucketed batches until max_steps updates ----
    best, best_step, step, epoch, bad_steps = -1.0, 0, 0, 0, 0
    t0 = time.time()
    run, gmax = {}, 0.0
    while step < max_steps:
        for idx in batches(items, a.batch_size, shuffle=True, seed=a.seed + epoch):
            if step >= max_steps:
                break
            model.train()
            with autocast(dev):
                losses = model.loss([pick(i) for i in idx], aligner)
            loss = sum(losses.values())  # equal weights: each task loss is already normalized per word
            # A non-finite loss or gradient skips the step instead of applying it: one bad batch must not poison the
            # weights (clipping a nan norm would scale every gradient by nan). Many in a row means a real bug: abort.
            if not torch.isfinite(loss):
                bad_steps += 1
                p(f"step {step}: non-finite loss, skipping ({bad_steps})")
                opt.zero_grad(set_to_none=True)
                if bad_steps > 50:
                    sys.exit("too many non-finite losses, aborting")
                continue
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                # finite loss but inf/nan grads: clipping would scale every grad by nan and poison all weights
                bad_steps += 1
                badp = [n for n, q in model.named_parameters() if q.grad is not None and not torch.isfinite(q.grad).all()]
                badp.sort(key=lambda n: n.startswith("encoder."))  # heads first: nan flows backward from there
                p(f"step {step}: non-finite grad norm, skipping ({bad_steps}) "
                  + " ".join(f"{k}={v.item():.3f}" for k, v in losses.items())
                  + f" n_bad_params={len(badp)} first={badp[:8]}")
                opt.zero_grad(set_to_none=True)
                if bad_steps > 50:
                    sys.exit("too many non-finite steps, aborting")
                continue
            gmax = max(gmax, gn.item())
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            d = min(a.ema, (1 + step) / (10 + step))  # warm-up: early EMA follows the weights closely
            with torch.no_grad():
                for n, q in ema_params:
                    ema[n].mul_(d).add_(q.detach().float(), alpha=1 - d)
            for k, v in losses.items():  # running averages for the log only
                run[k] = 0.98 * run.get(k, v.item()) + 0.02 * v.item()
            if step % 50 == 0:
                p(f"step {step} " + " ".join(f"{k}={v:.3f}" for k, v in run.items())
                  + f" gmax={gmax:.1f} {time.time() - t0:.0f}s")
                gmax = 0.0
            # dev evaluation with the EMA weights; selection score = mean of LAS, MLAS and BLEX
            if step % eval_every == 0 or step == max_steps:
                swap_ema()
                pred = os.path.join(a.out, "dev.pred.conllu")
                predict_file(model, aligner, dev_path, pred)
                m = evaluate_files(dev_path, pred)
                score = (m["LAS"] + m["MLAS"] + m["BLEX"]) / 3
                p(f"EVAL-EMA step {step} " + " ".join(f"{k}={m[k]:.2f}" for k in METRICS) + f" sel={score:.2f}")
                mix = model.mix["all"]
                p(f"  mix all: gamma={mix.gamma.item():.2f} w=" + " ".join(f"{x:.2f}" for x in mix.w.softmax(0).tolist()))
                if score > best:
                    best, best_step = score, step
                    save_model(model, a.out)
                    p(f"  saved best (sel={best:.2f})")
                swap_ema()
        epoch += 1

    p(f"done. best sel={best:.2f} at step {best_step}")
    model, aligner = load_model(a.out, dev)  # the selected checkpoint, reloaded exactly as a user would
    lexicon.fit(model, aligner, a.train, dev_path, a.out, log=p)  # lemma lexicon veto: on only if it helps on dev
    model.lexicon = lexicon.load(a.out)
    final = {}
    for split, path in [("dev", dev_path), ("test", a.test)]:
        if not path:
            continue
        pred = os.path.join(a.out, f"{split}.pred.conllu")
        predict_file(model, aligner, path, pred)
        final[split] = evaluate_files(path, pred)
        p(f"FINAL {split} " + " ".join(f"{k}={final[split][k]:.2f}" for k in METRICS))
    save_json(final, os.path.join(a.out, "scores.json"))


if __name__ == "__main__":
    main()
