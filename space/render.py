"""HTML/SVG rendering of parsed sentences for the demo: one arc diagram per sentence (forms, UPOS, lemmas,
multiword tokens bracketed underneath), with no dependencies beyond the standard library. Colours follow the page
theme through currentColor and Gradio's CSS variables."""
import html

FORM_PX, SMALL_PX = 8.4, 6.6   # approximate glyph widths at 14px / 11px
GAP, LEVEL_H, BASE_H = 18, 26, 22


def _width(w):
    return max(len(w.form) * FORM_PX, len(w.upos) * SMALL_PX, len(w.lemma) * SMALL_PX, 24) + GAP


def sentence_svg(sent):
    words = sent.words
    if not words:
        return ""
    xs, x = [], 10.0
    for w in words:
        wd = _width(w)
        xs.append(x + wd / 2)
        x += wd
    width = x + 10
    arcs = [(i, w.head - 1, w.deprel) for i, w in enumerate(words) if w.head > 0 and w.head - 1 != i]
    # arc level: 1 + the highest level of the arcs nested inside it
    level = {}
    for i, h, _ in sorted(arcs, key=lambda a: abs(a[0] - a[1])):
        lo, hi = min(i, h), max(i, h)
        level[i] = 1 + max([level[j] for j, k, _ in arcs if j in level and lo <= min(j, k) and max(j, k) <= hi
                            and (j, k) != (i, h)] or [0])
    top = BASE_H + LEVEL_H * max(level.values() or [1]) + 18
    y0 = top  # arcs end here; text below
    has_mwt = any(t.is_mwt for t in sent.tokens)
    height = y0 + 58 + (22 if has_mwt else 0)
    halo = 'paint-order="stroke" stroke="var(--background-fill-primary, #fff)" stroke-width="4" stroke-linejoin="round"'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
           f'viewBox="0 0 {width:.0f} {height:.0f}" style="color: var(--body-text-color, #222); font-family: '
           f'var(--font, system-ui, sans-serif)" role="img" aria-label="{html.escape(sent_text(sent), quote=True)}">',
           '<defs><marker id="ah" viewBox="0 0 8 8" refX="8" refY="4" markerWidth="7" markerHeight="7" '
           'orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="currentColor"/></marker></defs>']
    for i, h, rel in arcs:
        xd, xh = xs[i], xs[h]
        off = 4 if xd > xh else -4  # separate arcs leaving/entering the same word
        ya = y0 - BASE_H - LEVEL_H * (level[i] - 1)
        out.append(f'<path d="M{xh + off:.1f},{y0 - 2} C{xh + off:.1f},{ya} {xd:.1f},{ya} {xd:.1f},{y0 - 4}" '
                   f'fill="none" stroke="currentColor" stroke-opacity="0.55" stroke-width="1.2" marker-end="url(#ah)"/>')
        ly = y0 - BASE_H - LEVEL_H * (level[i] - 1) + (LEVEL_H * 0.1)
        out.append(f'<text x="{(xh + xd) / 2:.1f}" y="{ly + 3:.1f}" text-anchor="middle" font-size="11" '
                   f'fill="var(--color-accent, #2563eb)" {halo}>{html.escape(rel)}</text>')
    for i, w in enumerate(words):
        if w.head == 0:
            out.append(f'<path d="M{xs[i]:.1f},8 L{xs[i]:.1f},{y0 - 4}" stroke="currentColor" stroke-opacity="0.55" '
                       f'stroke-width="1.2" marker-end="url(#ah)"/>')
            out.append(f'<text x="{xs[i] + 4:.1f}" y="18" font-size="11" fill="var(--color-accent, #2563eb)">'
                       f'{html.escape(w.deprel)}</text>')
        out.append(f'<text x="{xs[i]:.1f}" y="{y0 + 14}" text-anchor="middle" font-size="14" fill="currentColor">'
                   f'<title>{html.escape(feature_tip(w))}</title>{html.escape(w.form)}</text>')
        out.append(f'<text x="{xs[i]:.1f}" y="{y0 + 30}" text-anchor="middle" font-size="11" fill="currentColor" '
                   f'fill-opacity="0.65">{html.escape(w.upos)}</text>')
        out.append(f'<text x="{xs[i]:.1f}" y="{y0 + 45}" text-anchor="middle" font-size="11" font-style="italic" '
                   f'fill="currentColor" fill-opacity="0.65">{html.escape(w.lemma)}</text>')
    if has_mwt:  # bracket under the words of each multiword token, with the surface form
        k = 0
        for t in sent.tokens:
            n = len(t.words)
            if n > 1:
                a, b = xs[k] - _width(t.words[0]) / 2 + 4, xs[k + n - 1] + _width(t.words[-1]) / 2 - 4
                y = y0 + 52
                out.append(f'<path d="M{a:.1f},{y} L{a:.1f},{y + 5} L{b:.1f},{y + 5} L{b:.1f},{y}" fill="none" '
                           f'stroke="currentColor" stroke-opacity="0.45"/>')
                out.append(f'<text x="{(a + b) / 2:.1f}" y="{y + 18}" text-anchor="middle" font-size="12" '
                           f'fill="currentColor">{html.escape(t.form)}</text>')
            k += n
    out.append("</svg>")
    return "".join(out)


def feature_tip(w):
    return f"{w.form}  lemma={w.lemma}  {w.upos}  {w.xpos}  {w.feats}"


def sent_text(sent):
    for c in sent.comments:
        if c.startswith("# text = "):
            return c[len("# text = "):]
    return " ".join(t.form for t in sent.tokens)


def render_doc(doc, max_sents=50):
    parts = ['<div style="display:flex;flex-direction:column;gap:18px">']
    for k, s in enumerate(doc[:max_sents]):
        parts.append('<div><div style="font-size:13px;opacity:.75;margin-bottom:4px">'
                     f'{k + 1}. {html.escape(sent_text(s))}</div>'
                     f'<div style="overflow-x:auto">{sentence_svg(s)}</div></div>')
    if len(doc) > max_sents:
        parts.append(f'<div style="opacity:.75">… {len(doc) - max_sents} more sentences in the CoNLL-U output.</div>')
    parts.append("</div>")
    return "".join(parts)
