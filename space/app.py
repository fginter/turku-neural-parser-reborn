"""Web demo: text in, CoNLL-U and dependency trees out. Runs locally and as a Hugging Face Space (ZeroGPU).

Local:  pip install -e '.[demo]'   (from the repository root)
        python space/app.py --models PACK_ROOT [--port 7860] [--device cpu|cuda|mps] [--preload fi_tdt en_ewt]
        then open http://localhost:7860
PACK_ROOT is a local directory of packs (python -m udmono.packs export ...) or a Hub repo id ($UDMONO_MODELS).
Treebanks are loaded on first use; all share one base encoder, so each extra treebank costs ~0.1-0.2 GB.
"""
import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repo checkout without install
import gradio as gr

from render import render_doc
from udmono.api import Pipeline

try:  # Hugging Face ZeroGPU: a GPU is attached only while a @spaces.GPU function runs
    import spaces
    gpu = spaces.GPU
except ImportError:
    def gpu(f):
        return f

EXAMPLES = {
    "fi": "Turun yliopistossa kehitetty jäsennin analysoi tekstin. Se tunnistaa lauseet, sanat ja niiden suhteet!",
    "en": "The parser was developed in Turku. It splits raw text into sentences and words, and finds their relations.",
    "fr": "Le parseur a été développé à Turku. Il découpe le texte en phrases et en mots, puis les analyse.",
    "de": "Der Parser wurde in Turku entwickelt. Er zerlegt Rohtext in Sätze und Wörter und analysiert sie.",
    "es": "El analizador se desarrolló en Turku. Divide el texto en oraciones y palabras, y las analiza.",
    "it": "Il parser è stato sviluppato a Turku. Divide il testo in frasi e parole e le analizza.",
    "cs": "Parser byl vyvinut v Turku. Rozdělí text na věty a slova a určí jejich vztahy.",
    "pl": "Parser został opracowany w Turku. Dzieli tekst na zdania i słowa oraz analizuje ich relacje.",
    "ru": "Парсер был разработан в Турку. Он делит текст на предложения и слова и определяет связи между ними.",
}
FORMATS = {"Raw text": "text", "One sentence per line": "sentences", "Tokenized (one sentence per line)": "tokenized",
           "CoNLL-U": "conllu"}


def build(a):
    nlp = Pipeline(models=a.models, device=a.device)
    if a.preload:
        nlp.load(*a.preload)
    cat = nlp.available
    choices = [(f"{code} · {t['language_name']} ({t['treebank'].rsplit('-', 1)[-1]}, UD {t['ud_version']})", code)
               for code, t in sorted(cat.items(), key=lambda kv: (kv[1]["language_name"], kv[0]))]
    first = a.preload[0] if a.preload else ("en_ewt" if "en_ewt" in cat else choices[0][1])

    def example(code):
        return EXAMPLES.get(cat[code]["language"], "")

    @gpu
    def parse(text, code, fmt_label):
        fmt = FORMATS[fmt_label]
        if not text.strip():
            return "", "", "Enter some text.", None
        if len(text) > a.max_chars:
            return "", "", f"Input is limited to {a.max_chars} characters in this demo.", None
        t0 = time.time()
        fresh = code not in nlp.treebanks
        nlp.load(code)
        t1 = time.time()
        if fmt == "text":
            doc = nlp.parse_text(text, treebank=code)
        elif fmt == "conllu":
            doc = nlp.parse_conllu(text, treebank=code)
        else:
            doc = nlp.parse_lines(text, fmt, treebank=code)
        t2 = time.time()
        conllu = doc.conllu
        path = os.path.join(tempfile.mkdtemp(), f"{code}.conllu")
        with open(path, "w", encoding="utf-8") as f:
            f.write(conllu)
        n_tok = sum(len(s.tokens) for s in doc)
        stats = (f"{len(doc)} sentences, {n_tok} tokens in {t2 - t1:.2f} s on {nlp.device.type}"
                 + (f" (+ {t1 - t0:.1f} s loading {code})" if fresh else ""))
        return render_doc(doc), conllu, stats, path

    with gr.Blocks(title="UD parser demo") as demo:
        gr.Markdown("## Universal Dependencies parser\nRaw text → sentences, tokens, lemmas, POS tags, morphological "
                    "features and dependency trees (CoNLL-U). One XLM-R-large encoder with a LoRA adapter pack per "
                    "treebank.")
        with gr.Row():
            tb = gr.Dropdown(choices=choices, value=first, label="Treebank", scale=3)
            fmt = gr.Dropdown(choices=list(FORMATS), value="Raw text", label="Input format", scale=2)
        text = gr.Textbox(value=example(first), lines=6, label="Input", max_length=a.max_chars)
        with gr.Row():
            btn = gr.Button("Parse", variant="primary")
            ex = gr.Button("Example")
        stats = gr.Markdown()
        with gr.Tabs():
            with gr.Tab("Trees"):
                trees = gr.HTML()
            with gr.Tab("CoNLL-U"):
                conllu = gr.Code(language=None, lines=20)
        file = gr.File(label="Download CoNLL-U")
        btn.click(parse, [text, tb, fmt], [trees, conllu, stats, file])
        text.submit(parse, [text, tb, fmt], [trees, conllu, stats, file])
        ex.click(example, tb, text)
    demo.queue(default_concurrency_limit=1)  # one shared model whose active adapter is switched per request
    return demo


def main():
    ap = argparse.ArgumentParser(description="UD parser web demo")
    ap.add_argument("--models", default=os.environ.get("UDMONO_MODELS"),
                    help="pack root directory or Hub repo id (default: $UDMONO_MODELS)")
    ap.add_argument("--device", help="cpu, cuda or mps (default: cuda if available, else cpu)")
    ap.add_argument("--preload", nargs="*", default=[], help="treebanks to load at startup, e.g. fi_tdt en_ewt")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve on the network")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--max-chars", type=int, default=20000)
    a = ap.parse_args()
    build(a).launch(server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()
