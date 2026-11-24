"""HTML/SVG rendering of parsed sentences for the demo: one arc diagram per sentence (forms, UPOS, lemmas,
multiword tokens bracketed underneath), with no dependencies beyond the standard library. Colours follow the page
theme through currentColor and Gradio's CSS variables."""
import html

FORM_PX, SMALL_PX = 8.4, 6.6   # approximate glyph widths at 14px / 11px
GAP, LEVEL_H, BASE_H = 18, 24, 20
ATTACH, RADIUS = 4, 7   # spacing of arc ends at a word; corner radius


def _width(w):
    """Horizontal space of a word column: its widest label (form, UPOS, lemma) + a gap."""
    return max(len(w.form) * FORM_PX, len(w.upos) * SMALL_PX, len(w.lemma) * SMALL_PX, 24) + GAP


def sentence_svg(sent):
    """One sentence as an inline SVG arc diagram: arcs above (labels on the arcs, arrows towards the dependent, the
    root marked by a vertical line from the top), then form / UPOS / lemma per word, MWT brackets underneath.
    Hovering a form shows its XPOS and FEATS. Empty string for an empty sentence."""
    words = sent.words
    if not words:
        return ""
    xs, x = [], 10.0
    for w in words:
        wd = _width(w)
        xs.append(x + wd / 2)
        x += wd
    width = x + 10
    # (dependent index, head index, label), 0-based; root attachments and self-loops are drawn separately / skipped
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
    halo = 'paint-order="stroke" stroke="var(--background-fill-primary, #fff)" stroke-width="5" stroke-linejoin="round"'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
           f'viewBox="0 0 {width:.0f} {height:.0f}" style="color: var(--body-text-color, #222); font-family: '
           f'var(--font, system-ui, sans-serif)" role="img" aria-label="{html.escape(sent_text(sent), quote=True)}">']
    # attachment x per arc end: the incoming arc at the word centre; outgoing arcs spread to the side they go to,
    # longer (higher) arcs closer to the centre so that they pass over the shorter ones without crossing
    head_x = {}
    for h in range(len(words)):
        for side in (-1, 1):
            out_arcs = sorted((a for a in arcs if a[1] == h and (a[0] - h) * side > 0), key=lambda a: -level[a[0]])
            for k, (i, _, _) in enumerate(out_arcs):
                head_x[i] = xs[h] + side * ATTACH * (k + 1)
    # each arc: up from the head, a rounded corner, across at its level's height, down to the dependent
    for i, h, rel in arcs:
        x1, x2 = head_x[i], xs[i]
        d = 1 if x2 > x1 else -1
        ya = y0 - BASE_H - LEVEL_H * (level[i] - 1)
        r = min(RADIUS, abs(x2 - x1) / 2, (y0 - ya) / 2)
        out.append(f'<path d="M{x1:.1f},{y0 - 2} L{x1:.1f},{ya + r:.1f} Q{x1:.1f},{ya:.1f} {x1 + d * r:.1f},{ya:.1f} '
                   f'L{x2 - d * r:.1f},{ya:.1f} Q{x2:.1f},{ya:.1f} {x2:.1f},{ya + r:.1f} L{x2:.1f},{y0 - 2}" '
                   'fill="none" stroke="currentColor" stroke-opacity="0.5" stroke-width="1.2"/>')
        mid, half = (x1 + x2) / 2, len(rel) * SMALL_PX / 2
        out.append(f'<text x="{mid:.1f}" y="{ya + 4:.1f}" text-anchor="middle" font-size="11" '
                   f'fill="var(--color-accent, #2563eb)" {halo}>{html.escape(rel)}</text>')
        out.append(_arrow(mid + d * (half + 7), ya, d, halo))
    for i, w in enumerate(words):  # root line, then the three text rows under each word
        if w.head == 0:
            out.append(f'<path d="M{xs[i]:.1f},8 L{xs[i]:.1f},{y0 - 2}" stroke="currentColor" stroke-opacity="0.5" '
                       'stroke-width="1.2"/>')
            out.append(f'<text x="{xs[i]:.1f}" y="16" text-anchor="middle" font-size="11" '
                       f'fill="var(--color-accent, #2563eb)" {halo}>{html.escape(w.deprel)}</text>')
            out.append(_arrow(xs[i], 26, 0, halo))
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


def _arrow(x, y, d, halo):
    """Small filled triangle at (x, y) pointing right (d=1), left (d=-1) or down (d=0)."""
    if d == 0:
        pts = f"{x - 4:.1f},{y - 3:.1f} {x + 4:.1f},{y - 3:.1f} {x:.1f},{y + 3:.1f}"
    else:
        pts = f"{x - 3 * d:.1f},{y - 4:.1f} {x + 3 * d:.1f},{y:.1f} {x - 3 * d:.1f},{y + 4:.1f}"
    return f'<polygon points="{pts}" fill="var(--color-accent, #2563eb)" {halo}/>'


def feature_tip(w):
    """Tooltip text of a word: form, lemma, UPOS, XPOS, FEATS."""
    return f"{w.form}  lemma={w.lemma}  {w.upos}  {w.xpos}  {w.feats}"


def sent_text(sent):
    """The sentence's # text, or its token forms joined by spaces."""
    for c in sent.comments:
        if c.startswith("# text = "):
            return c[len("# text = "):]
    return " ".join(t.form for t in sent.tokens)


def render_doc(doc, max_sents=50):
    """HTML for a parsed document: numbered sentence text + diagram, at most max_sents (the rest only counted)."""
    parts = ['<div style="display:flex;flex-direction:column;gap:18px">']
    for k, s in enumerate(doc[:max_sents]):
        parts.append('<div><div style="font-size:13px;opacity:.75;margin-bottom:4px">'
                     f'{k + 1}. {html.escape(sent_text(s))}</div>'
                     f'<div style="overflow-x:auto">{sentence_svg(s)}</div></div>')
    if len(doc) > max_sents:
        parts.append(f'<div style="opacity:.75">… {len(doc) - max_sents} more sentences in the CoNLL-U output.</div>')
    parts.append("</div>")
    return "".join(parts)
