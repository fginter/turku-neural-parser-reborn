"""Predict: python -m udmono.predict --model DIR --input in.conllu --output out.conllu [--eval]

Stage 1: input tokens (forms + SpaceAfter) are taken from the CoNLL-U input; everything
else (MWT expansion, tags, lemmas, trees) is predicted. --eval scores against the input.
"""
import argparse

import torch

from .train import evaluate_files, load_model, predict_file, METRICS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, aligner = load_model(a.model, dev)
    predict_file(model, aligner, a.input, a.output, a.batch_size)
    if a.eval:
        m = evaluate_files(a.input, a.output)
        print(" ".join(f"{k}={m[k]:.2f}" for k in METRICS))


if __name__ == "__main__":
    main()
