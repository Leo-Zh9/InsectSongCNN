"""Draws notes/progress.svg: each method tried, in order, for naming and for temperature, on fold-1 val.

The line is the network of record: a kept method moves it. A method not kept is a cross. Naming is top-1.
Temperature is recordist-balanced error; a method not kept sits at the network of record plus its measured change
against its own control run. Numbers come from notes/PROGRESS.md and the JSON files it cites.

    python3 tools/progress_chart.py
"""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notes" / "progress.svg"
W, LEFT, RIGHT, PLOT_H, PANEL = 880, 60, 20, 240, 384
INK, INK2, CROSS, GRID, AXIS = "#1a1a1a", "#4d4d4d", "#767676", "#ebebeb", "#b8b8b8"
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# name (| breaks the line), value, kept, label, label side (1 below, -1 above, 0 right)
NAMING = [("First CNN", 19.5, True, "19.5%", -1), ("Pretrained|+ rhythm", 54.7, True, "54.7%", -1),
          ("Own|network", 65.2, True, "65.2%", -1), ("ECOSoundSet|data", 70.4, True, "70.4%", -1),
          ("3 more|sources", 73.2, True, "73.2%", -1), ("Average|of 3", 76.3, False, "76.3%", -1),
          ("Noise|mixing", 75.6, True, "75.6%", 1), ("Average|of 4", 78.8, True, "78.8%", -1),
          ("Place + month|prior", 80.1, False, "80.1%", 1)]
TEMPERATURE = [("First|CNN", 3.67, True, "3.67", -1), ("Pretrained|+ rhythm", 3.06, True, "3.06", 1),
               ("Schedule|variants", 3.07, False, "+0.01", -1), ("Average|of 6", 3.14, False, "+0.08", -1),
               ("Museum|labels", 3.50, False, "+0.44", -1), ("Better|namer", 3.13, False, "+0.08", -1),
               ("Station|labels (1)", 3.09, False, "+0.03", -1), ("Naming|backbone", 3.18, False, "+0.13", -1),
               ("Cricket|head", 3.34, False, "+0.29", 0), ("Station|labels (2)", 2.80, True, "2.80", 1),
               ("4x station|labels", 2.94, False, "+0.14", -1), ("Tracking|loss", 3.00, False, "+0.20", -1)]


def text(x, y, s, size=13, fill=INK2, anchor="middle", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')


def panel(top, title, note, rows, colour, lo, hi, ticks, fmt, ref, ref_label, ref_at_end):
    out = [text(16, top - 38, title, 16, INK, "start", 600), text(16, top - 19, note, 13, INK2, "start")]
    y = lambda v: top + PLOT_H * (hi - v) / (hi - lo)  # noqa: E731
    step = (W - LEFT - RIGHT - 90) / (len(rows) - 1)
    x = lambda i: LEFT + 45 + i * step  # noqa: E731
    for t in ticks:
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}"/>')
        out.append(text(LEFT - 10, y(t) + 4.5, fmt(t), 13, INK2, "end"))
    out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{top + PLOT_H}" y2="{top + PLOT_H}" stroke="{AXIS}"/>')
    out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(ref):.1f}" y2="{y(ref):.1f}" stroke="{CROSS}" '
               f'stroke-width="1.5" stroke-dasharray="6 5"/>')
    out.append(text(W - RIGHT - 6 if ref_at_end else LEFT + 6, y(ref) - 7, ref_label, 13, INK2,
                    "end" if ref_at_end else "start"))
    record, line = {}, []
    for i, r in enumerate(rows):
        if r[2]:
            if line:
                line.append((x(i), line[-1][1]))
            line.append((x(i), y(r[1])))
        record[i] = line[-1][1]
    for i, r in enumerate(rows):
        if not r[2]:
            out.append(f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{y(r[1]):.1f}" y2="{record[i]:.1f}" '
                       f'stroke="{AXIS}" stroke-width="1.5"/>')
    out.append(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in line)}" fill="none" stroke="{colour}" '
               f'stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
    for i, (name, value, kept, label, side) in enumerate(rows):
        cx, cy = x(i), y(value)
        if kept:
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{colour}" stroke="#ffffff" stroke-width="2"/>')
            out.append(text(cx, cy + (24 if side > 0 else -13), label, 14, INK, weight=600))
        else:
            out.append(f'<path d="M{cx - 5:.1f} {cy - 5:.1f} l10 10 m0 -10 l-10 10" stroke="{CROSS}" '
                       f'stroke-width="2.5" stroke-linecap="round" fill="none"/>')
            if side == 0:
                out.append(text(cx + 13, cy + 4.5, label, 13, INK2, "start"))
            else:
                out.append(text(cx, cy + (24 if side > 0 else -13), label, 13, INK2))
        for k, part in enumerate(name.split("|")):
            out.append(text(cx, top + PLOT_H + 22 + 17 * k, part, 13, INK if kept else INK2, weight=600 if kept else 400))
    return out


def main():
    height = 2 * PANEL + 60
    body = [f'<rect width="{W}" height="{height}" fill="#ffffff"/>',
            f'<circle cx="24" cy="22" r="6" fill="{INK2}"/>', text(38, 27, "Kept", 14, INK, "start"),
            f'<path d="M95 17 l10 10 m0 -10 l-10 10" stroke="{CROSS}" stroke-width="2.5" stroke-linecap="round"/>',
            text(114, 27, "Tried, not kept", 14, INK, "start"),
            f'<line x1="232" x2="258" y1="22" y2="22" stroke="{CROSS}" stroke-width="1.5" stroke-dasharray="6 5"/>',
            text(266, 27, "Reference", 14, INK, "start")]
    body += panel(108, "Species naming", "Top-1 accuracy on new recordists. Higher is better.", NAMING, "#257de0", 0,
                  100, [0, 25, 50, 75, 100], lambda t: f"{t}%", 90, "Target 90%", False)
    body += panel(108 + PANEL, "Temperature", "Mean error in °C, each recordist weighted equally. Lower is better.",
                  TEMPERATURE, "#f47230", 2.6, 3.8, [2.6, 3.0, 3.4, 3.8], lambda t: f"{t:.1f}", 3.48,
                  "Chirp-rate formula 3.48", True)
    body.append(text(16, height - 16, "A temperature cross sits at the network of record plus its change against "
                     "its own control run.", 13, INK2, "start"))
    OUT.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" font-family="{FONT}" '
                   f'role="img" aria-label="Progress by method for species naming and temperature">\n'
                   + "\n".join(body) + "\n</svg>\n")
    print(OUT)


if __name__ == "__main__":
    main()
