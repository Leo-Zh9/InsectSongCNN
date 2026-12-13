"""Draws notes/progress.svg: each method tried, in order, for naming and for temperature, on fold-1 val.

The line is the network of record: a kept method moves it. A method not kept is a cross. Naming is top-1. Temperature is recordist-balanced
error; a method not kept sits at the network of record plus its measured change against its own control run.
Numbers come from notes/PROGRESS.md and the JSON files it cites.

    python3 tools/progress_chart.py
"""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notes" / "progress.svg"
W, LEFT, RIGHT, PLOT_H = 900, 58, 26, 200
INK, INK2, MUTED, GRID, AXIS = "#1a1a1a", "#666666", "#878787", "#e7e7e7", "#c2c2c2"
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# name, value, kept, label, label side (1 below, -1 above)
NAMING = [("First CNN", 19.5, True, "19.5%", -1), ("Pretrained + rhythm", 54.7, True, "54.7%", -1),
          ("Own network", 65.2, True, "65.2%", -1), ("+ ECOSoundSet", 70.4, True, "70.4%", -1),
          ("+ 3 more sources", 73.2, True, "73.2%", -1), ("Average of 3", 76.3, False, "76.3%", -1),
          ("Noise mixing", 75.6, True, "75.6%", -1), ("Average of 4 (NZ4)", 78.8, True, "78.8%", -1),
          ("Place + month prior", 80.1, False, "80.1%", 1)]
TEMPERATURE = [("First CNN", 3.67, True, "3.67", -1), ("Pretrained + rhythm", 3.06, True, "3.06", 1),
               ("Schedule variants", 3.07, False, "+0.01", -1), ("Average of 6", 3.14, False, "+0.08", -1),
               ("Museum labels", 3.50, False, "+0.44", -1), ("Better species guess", 3.13, False, "+0.08", -1),
               ("Station labels, test 1", 3.09, False, "+0.03", -1), ("Naming backbone", 3.18, False, "+0.13", -1),
               ("Cricket head", 3.34, False, "+0.29", -1), ("Station labels, test 2 (TW23)", 2.80, True, "2.80", 1)]


def text(x, y, s, size=12, fill=INK2, anchor="middle", weight=400, rotate=None):
    turn = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{turn}>{s}</text>')


def panel(top, title, rows, colour, lo, hi, ticks, fmt, ref, ref_label, ref_at_end):
    out = [text(LEFT - 40, top - 16, title, 13, INK, "start", 500)]
    y = lambda v: top + PLOT_H * (hi - v) / (hi - lo)  # noqa: E731
    step = (W - LEFT - RIGHT - 40) / (len(rows) - 1)
    x = lambda i: LEFT + 20 + i * step  # noqa: E731
    for t in ticks:
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}"/>')
        out.append(text(LEFT - 8, y(t) + 4, fmt(t), 11, INK2, "end"))
    out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{top + PLOT_H}" y2="{top + PLOT_H}" stroke="{AXIS}"/>')
    out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(ref):.1f}" y2="{y(ref):.1f}" stroke="{MUTED}" '
               f'stroke-width="1.5" stroke-dasharray="5 4"/>')
    out.append(text(W - RIGHT - 4 if ref_at_end else LEFT + 4, y(ref) - 6, ref_label, 12, MUTED,
                    "end" if ref_at_end else "start"))
    kept = []
    for i, r in enumerate(rows):
        if r[2]:
            if kept:
                kept.append((x(i), kept[-1][1]))
            kept.append((x(i), y(r[1])))
    out.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in kept)}" fill="none" stroke="{colour}" '
               f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    for i, (name, value, is_kept, label, side) in enumerate(rows):
        cx, cy = x(i), y(value)
        if is_kept:
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{colour}" stroke="#ffffff" stroke-width="2"/>')
            out.append(text(cx, cy + (20 if side > 0 else -11), label, 12, INK, weight=500))
        else:
            out.append(f'<path d="M{cx - 5:.1f} {cy - 5:.1f} l10 10 m0 -10 l-10 10" stroke="{MUTED}" stroke-width="2" '
                       f'stroke-linecap="round" fill="none"/>')
            out.append(text(cx, cy + (21 if side > 0 else -11), label, 11, MUTED))
        out.append(text(cx + 4, top + PLOT_H + 16, name, 11, INK2, "end", rotate=-28))
    return out


def main():
    gap = PLOT_H + 160
    body = [f'<rect width="{W}" height="{2 * gap + 34}" fill="#ffffff"/>',
            f'<circle cx="{LEFT - 34}" cy="20" r="5" fill="{INK2}"/>', text(LEFT - 24, 24, "Kept", 12, INK2, "start"),
            f'<path d="M{LEFT + 26} 15 l10 10 m0 -10 l-10 10" stroke="{MUTED}" stroke-width="2" stroke-linecap="round"/>',
            text(LEFT + 44, 24, "Tried, not kept", 12, INK2, "start"),
            f'<line x1="{LEFT + 148}" x2="{LEFT + 170}" y1="20" y2="20" stroke="{MUTED}" stroke-width="1.5" '
            f'stroke-dasharray="5 4"/>', text(LEFT + 178, 24, "Reference", 12, INK2, "start")]
    body += panel(78, "Species naming: top-1 on new recordists (higher is better)", NAMING, "#257de0", 0, 100,
                  [0, 20, 40, 60, 80, 100], lambda t: f"{t}%", 90, "Target 90%", False)
    body += panel(78 + gap, "Temperature: mean error in °C, each recordist weighted equally (lower is better)",
                  TEMPERATURE, "#f47230", 2.6, 3.8, [2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8], lambda t: f"{t:.1f}", 3.48,
                  "Chirp-rate formula 3.48", True)
    body.append(text(LEFT - 40, 2 * gap + 18, "A temperature cross sits at the network of record plus the change "
                     "against its own control run.", 11, MUTED, "start"))
    OUT.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {2 * gap + 34}" font-family="{FONT}" '
                   f'role="img" aria-label="Progress by method for species naming and temperature">\n'
                   + "\n".join(body) + "\n</svg>\n")
    print(OUT)


if __name__ == "__main__":
    main()
