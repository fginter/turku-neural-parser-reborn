"""Web demo: text in, CoNLL-U and dependency trees out (Gradio). One app for every deployment:

  laptop / server     udmono demo [--models ROOT] [--preload fi_tdt] [--host 0.0.0.0] [--port 7860]
  Google Colab        udmono demo --share          (Gradio prints a public *.gradio.live link)
  Hugging Face Space  space/app.py calls main() (ZeroGPU: a GPU is attached only while parse() runs)
  Rahti (CSC)         the container in deploy/rahti runs `udmono demo --host 0.0.0.0`

Needs the demo extra: pip install 'udmono[demo]'. ROOT is a pack root (directory, Hub repo id or URL; see
udmono/packs.py; default: the published models). Treebanks load on first use and share one base encoder, so each
extra treebank costs ~0.2 GB. --preload treebanks stay loaded; the others are dropped least recently used first
when more than --max-loaded are loaded.
"""
import argparse
import os
import tempfile
import time

from .render import render_doc


def _gpu_decorator():
    """Hugging Face ZeroGPU attaches a GPU only while a @spaces.GPU function runs; elsewhere this is a no-op."""
    try:
        import spaces
        return spaces.GPU
    except ImportError:
        return lambda f: f

EXAMPLES = {
    "fi": "Tämä ohjelma on kehitetty Turun yliopistossa. Se jakaa tekstin lauseiksi ja sanoiksi ja etsii niiden "
          "suhteet.",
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
    """The Gradio app for parsed options `a` (add_args): treebank and input-format pickers, input box, Parse and
    Example buttons, trees / CoNLL-U tabs and a download. One shared Pipeline; requests run one at a time."""
    import gradio as gr  # imported here: `udmono --help` and the other commands must not need gradio
    from .api import Pipeline
    gpu = _gpu_decorator()
    nlp = Pipeline(models=a.models, device=a.device)
    if a.preload:
        nlp.load(*a.preload)
    recent = list(nlp.treebanks)  # least recently used first
    pinned = set(recent)  # --preload: never dropped
    limit = max(a.max_loaded, len(pinned) + 1)  # room for at least one treebank besides the preloaded ones
    cat = nlp.available
    choices = [(f"{code} · {t['language_name']} ({t['treebank'].rsplit('-', 1)[-1]}, UD {t['ud_version']})", code)
               for code, t in sorted(cat.items(), key=lambda kv: (kv[1]["language_name"], kv[0]))]
    first = a.preload[0] if a.preload else ("en_ewt" if "en_ewt" in cat else choices[0][1])

    def example(code):
        """Example sentence in the treebank's language ('' if there is none)."""
        return EXAMPLES.get(cat[code]["language"], "")

    @gpu
    def parse(text, code, fmt_label):
        """One request: (re)load the treebank, bound memory, parse -> (trees HTML, CoNLL-U, status line, file)."""
        fmt = FORMATS[fmt_label]
        if not text.strip():
            return "", "", "Enter some text.", None
        if len(text) > a.max_chars:
            return "", "", f"Input is limited to {a.max_chars} characters in this demo.", None
        t0 = time.time()
        fresh = code not in nlp.treebanks
        nlp.load(code)
        if code in recent:
            recent.remove(code)
        recent.append(code)
        while len(recent) > limit:  # bound memory: drop the least recently used treebank that was not preloaded
            old = next(c for c in recent if c not in pinned)
            recent.remove(old)
            nlp.unload(old)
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


def add_args(ap):
    """Demo options; shared by `udmono demo` and `python -m udmono.demo`."""
    ap.add_argument("--models", default=os.environ.get("UDMONO_MODELS"),
                    help="pack root: directory, Hub repo id or URL (default: $UDMONO_MODELS, else the published models)")
    ap.add_argument("--device", help="cpu, cuda or mps (default: cuda if available, else cpu)")
    ap.add_argument("--preload", nargs="*", default=os.environ.get("UDMONO_PRELOAD", "").split(),
                    help="treebanks loaded at startup and never dropped, e.g. fi_tdt en_ewt (default: $UDMONO_PRELOAD)")
    ap.add_argument("--host", default=os.environ.get("UDMONO_HOST", "127.0.0.1"),
                    help="0.0.0.0 to serve on the network (containers)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--max-chars", type=int, default=20000, help="longest accepted input")
    ap.add_argument("--max-loaded", type=int, default=int(os.environ.get("UDMONO_MAX_LOADED", 8)),
                    help="most treebanks kept loaded, preloaded ones included; beyond that the least recently used "
                         "non-preloaded one is dropped (default 8, $UDMONO_MAX_LOADED). Memory, roughly: 2.5 GB for "
                         "the shared encoder + 0.2 GB per loaded treebank, + a few hundred MB while parsing")
    ap.add_argument("--share", action="store_true", help="public Gradio link (Colab, quick sharing)")


def run(a):
    """Build and serve the demo (blocks until stopped)."""
    build(a).launch(server_name=a.host, server_port=a.port, share=a.share)


def main(argv=None):
    """python -m udmono.demo (also used by space/app.py)."""
    from .cli import NO_COLOR
    ap = argparse.ArgumentParser(prog="udmono demo", description="UD parser web demo", **NO_COLOR)
    add_args(ap)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
